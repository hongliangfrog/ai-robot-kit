"""带时间戳的数据总线（差距 §2 通信与中间件）：进程内发布订阅、最近值、环形缓冲、按时间对齐查询、录制钩子。

顶级系统里传感器数据都带**采集时间戳**，并能按时间对齐（"这帧图像拍摄时底盘在哪"），
否则运动中的感知会有几厘米的系统误差。ROS 2 用 tf2 + message_filters 解决；本模块是单进程版的最小实现：

- `publish(topic, msg, stamp_s)`：写入环形缓冲（每个话题独立容量），同步回调订阅者；
- `latest(topic)` / `at(topic, t)`：最近值 / 时间最近的值；`interpolate_pose(topic, t)` 对 2D 位姿线性插值；
- `add_recorder(fn)`：所有消息都会交给录制函数（例如写 MCAP / 飞行记录器）；
- 线程安全（一把锁；回调在锁外执行，避免订阅者阻塞发布者）。

以后多进程时，把实现换成 ROS 2 / Zenoh / 共享内存，话题名与接口不变。
"""

from __future__ import annotations

import bisect
import math
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from emb_core.types import Pose2D, wrap_angle_rad


@dataclass(frozen=True)
class Message:
    topic: str
    stamp_s: float
    data: Any
    seq: int


Callback = Callable[[Message], None]


class _Topic:
    def __init__(self, capacity: int) -> None:
        self.buf: deque[Message] = deque(maxlen=capacity)
        self.subs: list[Callback] = []


class Bus:
    def __init__(self, default_capacity: int = 200) -> None:
        self._lock = threading.Lock()
        self._topics: dict[str, _Topic] = {}
        self._cap = int(default_capacity)
        self._recorders: list[Callback] = []
        self._seq = 0
        self.errors = 0

    def _topic(self, name: str, capacity: int | None = None) -> _Topic:
        t = self._topics.get(name)
        if t is None:
            t = self._topics[name] = _Topic(capacity or self._cap)
        return t

    def declare(self, topic: str, capacity: int) -> None:
        with self._lock:
            old = self._topics.get(topic)
            t = _Topic(capacity)
            if old is not None:
                t.buf.extend(old.buf)
                t.subs = old.subs
            self._topics[topic] = t

    def subscribe(self, topic: str, fn: Callback) -> Callable[[], None]:
        with self._lock:
            self._topic(topic).subs.append(fn)

        def unsubscribe() -> None:
            with self._lock:
                subs = self._topic(topic).subs
                if fn in subs:
                    subs.remove(fn)

        return unsubscribe

    def add_recorder(self, fn: Callback) -> None:
        with self._lock:
            self._recorders.append(fn)

    def publish(self, topic: str, data: Any, stamp_s: float) -> Message:
        with self._lock:
            self._seq += 1
            msg = Message(topic, float(stamp_s), data, self._seq)
            t = self._topic(topic)
            # 保持按时间有序（传感器偶尔乱序到达）：大多数情况直接追加
            if t.buf and t.buf[-1].stamp_s > msg.stamp_s:
                items = sorted([*t.buf, msg], key=lambda m: m.stamp_s)
                t.buf.clear()
                t.buf.extend(items[-(t.buf.maxlen or len(items)) :])
            else:
                t.buf.append(msg)
            subs = list(t.subs) + list(self._recorders)
        for fn in subs:
            try:
                fn(msg)
            except Exception:  # 订阅者异常不能影响发布者（统计后继续）
                self.errors += 1
        return msg

    def latest(self, topic: str) -> Message | None:
        with self._lock:
            t = self._topics.get(topic)
            return t.buf[-1] if t is not None and t.buf else None

    def history(self, topic: str) -> list[Message]:
        with self._lock:
            t = self._topics.get(topic)
            return list(t.buf) if t is not None else []

    def at(self, topic: str, stamp_s: float, max_dt_s: float = math.inf) -> Message | None:
        """时间最近的消息（|Δt| ≤ max_dt_s），没有则 None。"""
        h = self.history(topic)
        if not h:
            return None
        ts = [m.stamp_s for m in h]
        i = bisect.bisect_left(ts, stamp_s)
        best = min((j for j in (i - 1, i) if 0 <= j < len(h)), key=lambda j: abs(ts[j] - stamp_s))
        return h[best] if abs(ts[best] - stamp_s) <= max_dt_s else None

    def interpolate_pose(self, topic: str, stamp_s: float, max_gap_s: float = 0.5) -> Pose2D | None:
        """对 Pose2D 话题在时间上线性插值（航向按最短角插值）；超出范围或间隔过大返回 None。"""
        h = self.history(topic)
        if not h:
            return None
        ts = [m.stamp_s for m in h]
        i = bisect.bisect_left(ts, stamp_s)
        if i < len(h) and abs(ts[i] - stamp_s) < 1e-9:
            return h[i].data  # type: ignore[no-any-return]
        if i == 0 or i == len(h):
            return None
        a, b = h[i - 1], h[i]
        if b.stamp_s - a.stamp_s > max_gap_s:
            return None
        s = (stamp_s - a.stamp_s) / (b.stamp_s - a.stamp_s)
        pa, pb = a.data, b.data
        dyaw = wrap_angle_rad(pb.yaw_rad - pa.yaw_rad)
        return Pose2D(
            pa.x_m + s * (pb.x_m - pa.x_m),
            pa.y_m + s * (pb.y_m - pa.y_m),
            wrap_angle_rad(pa.yaw_rad + s * dyaw),
        )

    def topics(self) -> list[str]:
        with self._lock:
            return sorted(self._topics)
