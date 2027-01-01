"""评测统计：成功率置信区间、两组比较、延迟分位数。

只依赖标准库和 numpy，不引入 scipy。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.errors import ValidationError

# 标准正态分位数：双侧 95% 置信度
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Proportion:
    """成功率及其 Wilson 置信区间。"""

    successes: int
    trials: int
    low: float
    high: float

    @property
    def rate(self) -> float:
        return self.successes / self.trials if self.trials else float("nan")

    def __str__(self) -> str:
        if not self.trials:
            return "n/a (0 次试验)"
        return f"{self.rate:.1%} [{self.low:.1%}, {self.high:.1%}] ({self.successes}/{self.trials})"


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> Proportion:
    """Wilson score 区间。小样本和成功率接近 0 / 1 时比正态近似可靠（方案 0.2.3）。"""
    if trials < 0 or successes < 0 or successes > trials:
        raise ValidationError(f"非法计数：{successes}/{trials}")
    if trials == 0:
        return Proportion(0, 0, 0.0, 1.0)
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p + z2 / (2.0 * trials)) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)) / denom
    # 边界情况下 center±half 在数值上可能略越界
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == trials else min(1.0, center + half)
    return Proportion(successes, trials, low, high)


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_two_sided(a_success: int, a_trials: int, b_success: int, b_trials: int) -> float:
    """两组成功率差异的 Fisher 精确检验（双侧 p 值）。

    2x2 表：[[a_s, a_f], [b_s, b_f]]。双侧 p 值为所有概率不大于观测表的表的概率之和。
    """
    for s, n in ((a_success, a_trials), (b_success, b_trials)):
        if n < 0 or s < 0 or s > n:
            raise ValidationError(f"非法计数：{s}/{n}")
    total_success = a_success + b_success
    total = a_trials + b_trials
    if total == 0:
        return 1.0
    lo = max(0, total_success - b_trials)
    hi = min(a_trials, total_success)

    def log_p(x: int) -> float:
        return (
            _log_comb(a_trials, x)
            + _log_comb(b_trials, total_success - x)
            - _log_comb(total, total_success)
        )

    observed = log_p(a_success)
    p = 0.0
    for x in range(lo, hi + 1):
        lp = log_p(x)
        if lp <= observed + 1e-7:
            p += math.exp(lp)
    return min(1.0, p)


@dataclass(frozen=True)
class LatencyStats:
    count: int
    mean_s: float
    p50_s: float
    p95_s: float
    p99_s: float
    max_s: float

    def to_dict(self) -> dict[str, float]:
        return {
            "count": float(self.count),
            "mean_ms": self.mean_s * 1e3,
            "p50_ms": self.p50_s * 1e3,
            "p95_ms": self.p95_s * 1e3,
            "p99_ms": self.p99_s * 1e3,
            "max_ms": self.max_s * 1e3,
        }


def latency_stats(samples_s: Sequence[float]) -> LatencyStats:
    """延迟分位数（方案 6.4.4：报告 P50 / P95）。"""
    if not samples_s:
        nan = float("nan")
        return LatencyStats(0, nan, nan, nan, nan, nan)
    arr = np.asarray(samples_s, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    return LatencyStats(
        len(arr), float(arr.mean()), float(p50), float(p95), float(p99), float(arr.max())
    )
