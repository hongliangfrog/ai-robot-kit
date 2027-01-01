"""消息推送（能力盘点 §不具备 7：没有消息推送）。

机器人需要人时（故障、任务失败、需要回答追问、电量低、例行任务被跳过、SLO 告警）主动通知，
而不是等人来看控制台。

- `Notifier`：事件 → 通知规则 → 渠道；同类通知 `cooldown_s` 内只发一次（防刷屏）；
  静默时段只发 critical；
- 渠道（都实现 `send(title, body, severity) -> None`）：
  - `WebhookChannel`：POST JSON 到 https / 本机地址（企业微信 / 钉钉 / 飞书 / Slack 机器人、自建网关）；
    模板 `{"title", "body", "severity", "robot"}`，可按渠道改字段名；
  - `InboxChannel`：保存在内存 + 控制台 `/notifications` 拉取（不需要外网，默认启用）；
- 发送在后台线程，失败重试 2 次后丢弃并记日志，**绝不阻塞任务执行**。

内容只含错误码与人话说明，不含图像和位姿（隐私）。
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from emb_core.log import get_logger

_log = get_logger(__name__)
_ALLOWED = ("https://", "http://127.0.0.1", "http://localhost")


class Channel(Protocol):
    def send(self, title: str, body: str, severity: str) -> None: ...


@dataclass
class InboxChannel:
    items: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=200))
    _seq: int = 0

    def send(self, title: str, body: str, severity: str) -> None:
        self._seq += 1
        self.items.append(
            {
                "id": self._seq,
                "t": round(time.time(), 3),
                "title": title,
                "body": body,
                "severity": severity,
            }
        )

    def since(self, seq: int) -> list[dict[str, Any]]:
        return [i for i in self.items if i["id"] > seq]


class WebhookChannel:
    def __init__(
        self,
        url: str,
        robot: str = "robot",
        field_map: Mapping[str, str] | None = None,
        post: Callable[[str, bytes], None] | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        if not url.startswith(_ALLOWED):
            raise ValueError("推送地址必须是 https 或本机地址")
        self.url = url
        self.robot = robot
        self.field_map = dict(field_map or {})
        self.timeout_s = float(timeout_s)
        self._post = post or self._urllib

    def _urllib(self, url: str, body: bytes) -> None:
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s):  # noqa: S310（已限制 https / 本机）
            pass

    def send(self, title: str, body: str, severity: str) -> None:
        d = {"title": title, "body": body, "severity": severity, "robot": self.robot}
        d = {self.field_map.get(k, k): v for k, v in d.items()}
        self._post(self.url, json.dumps(d, ensure_ascii=False).encode("utf-8"))


# 事件 → (严重度, 标题模板)。fields 来自服务事件
RULES: dict[str, tuple[str, str]] = {
    "fault": ("critical", "机器人停机：{title}"),
    "task_failed": ("warning", "任务没做成：{title}"),
    "question": ("info", "机器人在问你：{question}"),
    "low_battery": ("warning", "电量低：{soc}"),
    "routine_skipped": ("info", "例行任务已跳过：{instruction}"),
    "slo_alert": ("warning", "服务指标告警：{slo}"),
    "map_change": ("info", "发现环境变化，需要确认地图"),
    "ota": ("info", "升级：{note}"),
}


class Notifier:
    def __init__(
        self,
        channels: Sequence[Channel],
        cooldown_s: float = 300.0,
        quiet: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.channels = list(channels)
        self.cooldown_s = float(cooldown_s)
        self.quiet = quiet
        self.clock = clock
        self._last: dict[str, float] = {}
        self._q: queue.Queue[tuple[str, str, str]] = queue.Queue(maxsize=100)
        self.sent = 0
        self.dropped = 0
        self._th: threading.Thread | None = None

    def start(self) -> None:
        self._th = threading.Thread(target=self._loop, name="notifier", daemon=True)
        self._th.start()

    def _loop(self) -> None:
        while True:
            title, body, sev = self._q.get()
            self._deliver(title, body, sev)

    def _deliver(self, title: str, body: str, sev: str) -> None:
        for ch in self.channels:
            for attempt in range(3):
                try:
                    ch.send(title, body, sev)
                    self.sent += 1
                    break
                except Exception as exc:
                    if attempt == 2:
                        self.dropped += 1
                        _log.warning(
                            "通知发送失败",
                            extra={"fields": {"channel": type(ch).__name__, "error": str(exc)}},
                        )
                    else:
                        time.sleep(0.5 * (attempt + 1))

    def notify(self, kind: str, dedupe_key: str = "", **fields: Any) -> bool:
        """按规则发通知；返回是否发送（冷却 / 静默时段内返回 False）。"""
        rule = RULES.get(kind)
        if rule is None:
            return False
        sev, tpl = rule
        if self.quiet is not None and self.quiet() and sev != "critical":
            return False
        key = f"{kind}:{dedupe_key}"
        now = self.clock()
        if now - self._last.get(key, -1e18) < self.cooldown_s:
            return False
        self._last[key] = now

        class _D(dict):  # 缺字段时模板里保留占位符名，不抛异常
            def __missing__(self, k: str) -> str:
                return k

        title = tpl.format_map(_D(fields))
        body = str(fields.get("advice") or fields.get("body") or "")
        if self._th is None:
            self._deliver(title, body, sev)  # 未启动后台线程（测试 / 同步模式）
        else:
            try:
                self._q.put_nowait((title, body, sev))
            except queue.Full:
                self.dropped += 1
        return True

    def on_service_event(self, ev: Mapping[str, Any]) -> None:
        """服务事件 → 通知（挂在 RobotService 事件流上）。"""
        k = str(ev.get("kind", ""))
        if k == "state" and ev.get("new") == "fault":
            from emb_apps.explain import explain

            ex = explain(str(ev.get("reason", "")))
            self.notify("fault", ex.code, title=ex.title, advice=ex.advice)
        elif k == "task_finished" and ev.get("status") == "failed":
            exd = dict(ev.get("explanation") or {})
            self.notify(
                "task_failed",
                str(exd.get("code", "")),
                title=exd.get("title", ""),
                advice=exd.get("advice", ""),
            )
        elif k == "question":
            opts = "、".join(o.get("label", "") for o in ev.get("options") or [])
            self.notify(
                "question",
                str(ev.get("id", "")),
                question=ev.get("question", ""),
                body=f"选项：{opts}",
            )
        elif k in ("slo_alert", "routine_skipped", "map_change", "ota", "low_battery"):
            self.notify(
                k,
                str(ev.get("slo") or ev.get("id") or ""),
                **{kk: v for kk, v in ev.items() if kk != "kind"},
            )
