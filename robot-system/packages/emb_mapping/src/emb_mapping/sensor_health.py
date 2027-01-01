"""传感器健康（SLAM 方案 S2）：频率、丢帧、延迟、卡死、噪声突增。

"设备还在返回数据"不等于"数据是对的"：激光电机停转仍会发一样的帧；相机驱动卡住会重复最后一帧；
IMU 温漂让静止噪声变大。每个流一个 `StreamHealth`：

- 频率：滑动窗口内的平均频率 < 期望 × `min_rate_ratio` → warning；
- 间隔：最大帧间隔 > `max_gap_s` → warning（掉帧）；超过 `stale_s` 没新数据 → critical；
- 卡死：连续 `frozen_n` 帧值（摘要）完全相同 → critical；
- 噪声：`noise_ref` 给出时，窗口内标准差 > 参考 × `noise_ratio` → warning；
- 输出与服务 `HealthIssue` 同构的字典。
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HealthConfig:
    expected_hz: float
    min_rate_ratio: float = 0.7
    max_gap_s: float | None = None
    stale_s: float = 1.0
    frozen_n: int = 10
    noise_ref: float | None = None
    noise_ratio: float = 3.0
    window: int = 100


class StreamHealth:
    def __init__(
        self, name: str, config: HealthConfig, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.name = name
        self.c = config
        self.clock = clock
        self.stamps: deque[float] = deque(maxlen=config.window)
        self.values: deque[float] = deque(maxlen=config.window)
        self._last_digest = ""
        self._same = 0

    def push(self, stamp_s: float, value: np.ndarray | float | None = None) -> None:
        self.stamps.append(float(stamp_s))
        if value is None:
            return
        a = np.asarray(value)
        dg = hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()
        self._same = self._same + 1 if dg == self._last_digest else 0
        self._last_digest = dg
        if a.size:
            self.values.append(float(np.nanmean(a.astype(float))))

    def check(self) -> list[dict[str, str]]:
        c = self.c
        out: list[dict[str, str]] = []

        def issue(sev: str, msg: str) -> None:
            out.append({"severity": sev, "source": f"sensor:{self.name}", "message": msg})

        now = self.clock()
        if not self.stamps:
            issue("critical", "没有数据")
            return out
        if now - self.stamps[-1] > c.stale_s:
            issue("critical", f"{now - self.stamps[-1]:.1f} s 没有新数据")
        if len(self.stamps) >= 5:
            ts = np.asarray(self.stamps)
            span = ts[-1] - ts[0]
            rate = (len(ts) - 1) / span if span > 0 else 0.0
            if rate < c.expected_hz * c.min_rate_ratio:
                issue("warning", f"频率 {rate:.1f} Hz < 期望 {c.expected_hz:.0f} Hz")
            gap = float(np.max(np.diff(ts)))
            if gap > (c.max_gap_s or 3.0 / c.expected_hz):
                issue("warning", f"最大帧间隔 {gap * 1000:.0f} ms（掉帧）")
        if self._same >= c.frozen_n:
            issue("critical", f"连续 {self._same} 帧数据完全相同（传感器可能卡死）")
        if c.noise_ref is not None and len(self.values) >= 20:
            sd = float(np.std(self.values))
            if sd > c.noise_ref * c.noise_ratio:
                issue("warning", f"噪声 {sd:.4f} > 参考 {c.noise_ref:.4f} × {c.noise_ratio}")
        return out


class SensorHealthMonitor:
    def __init__(self) -> None:
        self.streams: dict[str, StreamHealth] = {}

    def add(
        self, name: str, config: HealthConfig, clock: Callable[[], float] = time.monotonic
    ) -> StreamHealth:
        self.streams[name] = StreamHealth(name, config, clock)
        return self.streams[name]

    def check(self) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for s in self.streams.values():
            out += s.check()
        return out
