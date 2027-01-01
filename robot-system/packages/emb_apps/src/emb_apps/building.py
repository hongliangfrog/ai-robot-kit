"""楼宇对接（平台缺口 G7）：电梯呼梯 / 自动门开门的客户端。

楼宇厂商协议差异大，这里定义统一的最小 HTTP 协议（适配网关把它翻译成各家接口）：

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | /v1/elevator/call `{"elevator", "from_floor", "to_floor", "robot_id"}` | 呼梯 → `{"call_id"}` |
| GET | /v1/elevator/status?call_id= | `{"state": waiting|arrived_from|door_open_from|moving|arrived_to|door_open_to|done|failed, "car"}` |
| POST | /v1/elevator/hold `{"call_id", "seconds"}` | 保持开门（机器人进 / 出轿厢） |
| POST | /v1/elevator/release `{"call_id"}` | 释放（完成 / 放弃） |
| POST | /v1/door/open `{"door", "robot_id", "seconds"}` | 开门 → `{"ok"}` |

安全：只允许 https 或本机 http；请求带 `X-Emb-Timestamp` + `X-Emb-Signature`（HMAC-SHA256(secret, ts + "\\n" + body)）；
超时 5 s；密钥从环境变量 `EMB_BUILDING_SECRET` 读（不落盘、不写日志）。

`ElevatorRide`：呼梯 → 等到达本层开门 → 保持开门 → 导航进轿厢 → 释放保持 → 等到达目标层开门 → 保持 → 导航出轿厢 → 释放。
任一步超时 / 失败 → 返回失败原因，由 `FloorExecutor` 回退为"请人帮忙按电梯"。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

_LOCAL = ("127.0.0.1", "localhost", "::1")


def check_url(url: str) -> str:
    u = urllib.parse.urlparse(url)
    if u.scheme == "https" or (u.scheme == "http" and u.hostname in _LOCAL):
        return url.rstrip("/")
    raise ValueError("楼宇网关地址只允许 https，或本机 http")


def sign(secret: str, ts: str, body: bytes) -> str:
    return hmac.new(secret.encode(), ts.encode() + b"\n" + body, hashlib.sha256).hexdigest()


class BuildingClient:
    def __init__(
        self,
        base_url: str,
        robot_id: str,
        secret: str | None = None,
        timeout_s: float = 5.0,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.base = check_url(base_url)
        self.robot_id = robot_id
        self._secret = secret if secret is not None else os.environ.get("EMB_BUILDING_SECRET", "")
        if len(self._secret) < 16:
            raise ValueError("楼宇网关密钥至少 16 位（环境变量 EMB_BUILDING_SECRET）")
        self.timeout_s = float(timeout_s)
        self._open = opener or urllib.request.urlopen

    def _req(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None = None,
        query: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        url = self.base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        data = b"" if body is None else json.dumps(body, ensure_ascii=False).encode()
        ts = str(int(time.time()))
        req = urllib.request.Request(url, data=data if method == "POST" else None, method=method)
        req.add_header("Content-Type", "application/json")
        req.add_header("X-Emb-Timestamp", ts)
        req.add_header("X-Emb-Signature", sign(self._secret, ts, data))
        with self._open(req, timeout=self.timeout_s) as r:
            raw = r.read(64 * 1024)
        out = json.loads(raw.decode() or "{}")
        if not isinstance(out, dict):
            raise ValueError("楼宇网关应答应为 JSON 对象")
        return out

    def call_elevator(self, elevator: str, from_floor: str, to_floor: str) -> str:
        r = self._req(
            "POST",
            "/v1/elevator/call",
            {
                "elevator": elevator,
                "from_floor": from_floor,
                "to_floor": to_floor,
                "robot_id": self.robot_id,
            },
        )
        cid = str(r.get("call_id", ""))
        if not cid:
            raise RuntimeError("呼梯失败：网关没有返回 call_id")
        return cid

    def status(self, call_id: str) -> dict[str, Any]:
        return self._req("GET", "/v1/elevator/status", query={"call_id": call_id})

    def hold(self, call_id: str, seconds: float) -> None:
        self._req("POST", "/v1/elevator/hold", {"call_id": call_id, "seconds": float(seconds)})

    def release(self, call_id: str) -> None:
        self._req("POST", "/v1/elevator/release", {"call_id": call_id})

    def open_door(self, door: str, seconds: float = 10.0) -> bool:
        return bool(
            self._req(
                "POST",
                "/v1/door/open",
                {"door": door, "robot_id": self.robot_id, "seconds": float(seconds)},
            ).get("ok")
        )


@dataclass
class ElevatorRide:
    client: Any  # BuildingClient
    navigate: Callable[[str], bool]  # 地点名 → 是否到达（门口、轿厢内、出门点）
    switch_floor: Callable[[str], bool]  # 到达目标层后切地图 + 重定位
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    wait_s: float = 180.0
    poll_s: float = 1.0
    hold_s: float = 20.0

    def _wait(self, cid: str, states: tuple[str, ...]) -> str:
        t0 = self.clock()
        while self.clock() - t0 < self.wait_s:
            s = str(self.client.status(cid).get("state", ""))
            if s in states:
                return s
            if s == "failed":
                return s
            self.sleep(self.poll_s)
        return "timeout"

    def ride(
        self, elevator: str, from_floor: str, to_floor: str, inside_place: str, exit_place: str
    ) -> tuple[bool, str]:
        try:
            cid = self.client.call_elevator(elevator, from_floor, to_floor)
        except Exception as exc:
            return False, f"call_failed: {exc}"
        try:
            s = self._wait(cid, ("door_open_from",))
            if s != "door_open_from":
                return False, f"elevator_{s}"
            self.client.hold(cid, self.hold_s)
            if not self.navigate(inside_place):
                return False, "enter_failed"
            self.client.release(cid)  # 进厢后释放保持：电梯开始运行
            s = self._wait(cid, ("door_open_to",))
            if s != "door_open_to":
                return False, f"elevator_{s}"
            self.client.hold(cid, self.hold_s)
            if not self.switch_floor(to_floor):
                return False, "relocalize_failed"
            if not self.navigate(exit_place):
                return False, "exit_failed"
            return True, "done"
        finally:
            try:
                self.client.release(cid)
            except Exception:
                pass
