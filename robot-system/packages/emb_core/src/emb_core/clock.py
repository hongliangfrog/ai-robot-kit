"""时钟。

所有时间戳都是单调时钟秒。真机用 `MonotonicClock`，仿真用 `SimClock`：
`SimClock.sleep_until_s` 直接把时间推进到目标时刻，因此同一套控制循环在仿真中不做真实等待、结果可复现。
详见 docs/architecture.md 第 4 节。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from emb_core.errors import ValidationError


@runtime_checkable
class Clock(Protocol):
    """单调时钟接口。"""

    def now_s(self) -> float:
        """当前时刻（秒）。"""
        ...

    def sleep_until_s(self, t_s: float) -> None:
        """阻塞到时刻 `t_s`；已过期则立即返回。"""
        ...


class MonotonicClock:
    """基于 `time.monotonic` 的真实时钟。"""

    def now_s(self) -> float:
        return time.monotonic()

    def sleep_until_s(self, t_s: float) -> None:
        remaining = t_s - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)


class SimClock:
    """仿真时钟：睡眠即推进时间，不做真实等待。"""

    def __init__(self, start_s: float = 0.0) -> None:
        self._t_s = float(start_s)

    def now_s(self) -> float:
        return self._t_s

    def sleep_until_s(self, t_s: float) -> None:
        if t_s > self._t_s:
            self._t_s = float(t_s)

    def advance_s(self, dt_s: float) -> None:
        """手动推进时间。"""
        if dt_s < 0:
            raise ValidationError(f"时间不能倒退：dt_s={dt_s}")
        self._t_s += dt_s


@dataclass
class RateStats:
    """固定频率循环的统计。"""

    ticks: int = 0
    overruns: int = 0
    max_lateness_s: float = 0.0


class RateTimer:
    """固定频率定时器。

    每次 `sleep()` 等到下一个周期起点。某次迭代超时时不追赶（丢弃错过的周期），
    并记入 `stats.overruns`，避免连续超时后突发执行。
    """

    def __init__(self, clock: Clock, rate_hz: float) -> None:
        if not (rate_hz > 0 and math.isfinite(rate_hz)):
            raise ValidationError(f"rate_hz 必须为正数：{rate_hz}")
        self._clock = clock
        self.period_s = 1.0 / rate_hz
        self._next_s = clock.now_s() + self.period_s
        self.stats = RateStats()

    def sleep(self) -> None:
        """等待到下一个周期起点。"""
        now = self._clock.now_s()
        self.stats.ticks += 1
        if now > self._next_s:
            lateness = now - self._next_s
            self.stats.overruns += 1
            self.stats.max_lateness_s = max(self.stats.max_lateness_s, lateness)
            missed = math.floor(lateness / self.period_s) + 1
            self._next_s += missed * self.period_s
        self._clock.sleep_until_s(self._next_s)
        self._next_s += self.period_s
