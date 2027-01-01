"""第三方集成（企业待办 E10）：出站事件订阅（工单 / 楼宇 / IM 系统）与入站签名校验。

出站（机器人 → 客户系统）：
- `Subscription(url, events, secret)`：订阅哪些事件类型（`task_finished`、`state`、`question` …，支持 `*`）；
- 报文 `{id, type, t, robot_id, data}`，请求头 `X-Emb-Signature: t=<时间>,v1=<HMAC-SHA256(secret, t.body)>`
  （与 Stripe webhook 同样的签名方式，接收方可防伪造、防重放）；
- 后台线程投递，失败指数退避重试（最多 `max_attempts` 次），仍失败进死信（可查询、可手动重投）。

入站（客户系统 → 机器人）：`verify_inbound(headers, body, secret, tolerance_s)`：校验签名与时间窗，
通过后才允许调用 `/tasks`（例如工单系统"送药到 305 房"）。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import queue
import threading
import time
import urllib.request
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_ALLOWED = ("https://", "http://127.0.0.1", "http://localhost")


def sign(secret: bytes, body: bytes, t: int | None = None) -> str:
    ts = int(time.time() if t is None else t)
    mac = hmac.new(secret, f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def verify_inbound(
    headers: Mapping[str, str],
    body: bytes,
    secret: bytes,
    tolerance_s: float = 300.0,
    now: float | None = None,
) -> bool:
    hdr = next((v for k, v in headers.items() if k.lower() == "x-emb-signature"), "")
    parts = dict(p.split("=", 1) for p in hdr.split(",") if "=" in p)
    try:
        ts = int(parts.get("t", ""))
    except ValueError:
        return False
    t = time.time() if now is None else now
    if abs(t - ts) > tolerance_s:
        return False
    want = hmac.new(secret, f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(parts.get("v1", ""), want)


@dataclass
class Subscription:
    id: str
    url: str
    events: tuple[str, ...]
    secret: bytes
    active: bool = True

    def wants(self, kind: str) -> bool:
        return self.active and ("*" in self.events or kind in self.events)


@dataclass
class Delivery:
    sub: str
    body: bytes
    attempts: int = 0
    next_t: float = 0.0
    last_error: str = ""


class Integrations:
    def __init__(
        self,
        robot_id: str,
        post: Callable[[str, bytes, Mapping[str, str]], int] | None = None,
        max_attempts: int = 6,
        base_delay_s: float = 2.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.robot_id = robot_id
        self.subs: dict[str, Subscription] = {}
        self._post = post or self._urllib
        self.max_attempts = int(max_attempts)
        self.base = float(base_delay_s)
        self.clock = clock
        self._q: queue.Queue[Delivery] = queue.Queue(maxsize=1000)
        self._retry: list[Delivery] = []
        self.dead: deque[Delivery] = deque(maxlen=500)
        self.sent = 0
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    @staticmethod
    def _urllib(url: str, body: bytes, headers: Mapping[str, str]) -> int:
        req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310（已限制 https / 本机）
            return int(r.status)

    def subscribe(self, url: str, events: Sequence[str], secret: bytes) -> Subscription:
        if not url.startswith(_ALLOWED):
            raise ValueError("订阅地址必须是 https 或本机地址")
        if len(secret) < 16:
            raise ValueError("签名密钥至少 16 字节")
        s = Subscription(uuid.uuid4().hex[:8], url, tuple(events), secret)
        self.subs[s.id] = s
        return s

    def on_event(self, ev: Mapping[str, Any]) -> None:
        kind = str(ev.get("kind", ""))
        for s in self.subs.values():
            if s.wants(kind):
                body = json.dumps(
                    {
                        "id": uuid.uuid4().hex,
                        "type": kind,
                        "t": ev.get("t", self.clock()),
                        "robot_id": self.robot_id,
                        "data": dict(ev),
                    },
                    ensure_ascii=False,
                    default=str,
                ).encode()
                try:
                    self._q.put_nowait(Delivery(s.id, body))
                except queue.Full:
                    self.dead.append(Delivery(s.id, body, last_error="queue_full"))

    def _deliver(self, d: Delivery) -> bool:
        s = self.subs.get(d.sub)
        if s is None or not s.active:
            return True
        d.attempts += 1
        try:
            code = self._post(
                s.url,
                d.body,
                {
                    "Content-Type": "application/json",
                    "X-Emb-Signature": sign(s.secret, d.body, int(self.clock())),
                },
            )
            ok = 200 <= code < 300
            d.last_error = "" if ok else f"HTTP {code}"
        except Exception as exc:
            ok, d.last_error = False, f"{type(exc).__name__}: {exc}"
        if ok:
            self.sent += 1
            return True
        if d.attempts >= self.max_attempts:
            self.dead.append(d)
            return True
        d.next_t = self.clock() + self.base * (2 ** (d.attempts - 1))
        self._retry.append(d)
        return False

    def pump(self) -> None:
        """处理一轮（后台线程循环调用；测试里可直接调用）。"""
        now = self.clock()
        due = [d for d in self._retry if d.next_t <= now]
        self._retry = [d for d in self._retry if d.next_t > now]
        for d in due:
            self._deliver(d)
        while True:
            try:
                d = self._q.get_nowait()
            except queue.Empty:
                break
            self._deliver(d)

    def start(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                self.pump()
                time.sleep(0.5)

        self._th = threading.Thread(target=loop, name="integrations", daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()

    def redeliver_dead(self) -> int:
        n = 0
        while self.dead:
            d = self.dead.popleft()
            d.attempts, d.next_t = 0, 0.0
            self._retry.append(d)
            n += 1
        return n
