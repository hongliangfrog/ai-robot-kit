"""端侧推理基准（模型全链路 M7）：延迟分布、首次调用耗时、内存增量，并判断是否满足控制周期。

- 预热 `warmup` 次后测 `iterations` 次；报告 P50 / P90 / P99 / 最大值；
- `budget_s`：策略周期（`LoopConfig.policy_period_s`）；P99 > 预算 × `margin` → 不满足实时；
- 内存：`tracemalloc` 峰值（Python 侧分配；原生库分配看 RSS 差值，Linux 读 /proc/self/status）。
"""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


@dataclass
class BenchReport:
    first_call_s: float
    p50_s: float
    p90_s: float
    p99_s: float
    max_s: float
    iterations: int
    py_peak_mb: float
    rss_delta_mb: float | None
    budget_s: float | None
    realtime_ok: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def run(
    fn: Callable[[], Any],
    iterations: int = 200,
    warmup: int = 10,
    budget_s: float | None = None,
    margin: float = 0.8,
    clock: Callable[[], float] = time.perf_counter,
) -> BenchReport:
    rss0 = _rss_mb()
    tracemalloc.start()
    t0 = clock()
    fn()
    first = clock() - t0
    for _ in range(max(0, warmup - 1)):
        fn()
    lat = np.empty(iterations)
    for i in range(iterations):
        t = clock()
        fn()
        lat[i] = clock() - t
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss1 = _rss_mb()
    p99 = float(np.percentile(lat, 99))
    ok = None if budget_s is None else p99 <= budget_s * margin
    return BenchReport(
        first,
        float(np.percentile(lat, 50)),
        float(np.percentile(lat, 90)),
        p99,
        float(lat.max()),
        iterations,
        peak / 1e6,
        None if rss0 is None or rss1 is None else rss1 - rss0,
        budget_s,
        ok,
    )
