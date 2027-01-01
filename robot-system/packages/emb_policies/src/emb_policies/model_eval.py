"""统一离线评测报告与门禁（模型全链路 M3）。

把三类证据合成一份报告，对比基线给出"能不能注册 / 进灰度"的结论：
- **闭环成功率**（仿真评测 / 场景回归）：k / n + Wilson 区间；
- **开环回放误差**（`emb_eval.replay`）：平均 / 最大关节误差；
- **安全事件**：评测中安全链急停次数（必须为 0）；
- **延迟**：`benchmark` 的 P99 与控制周期。

门禁规则（全部满足才通过）：
1. 安全事件 = 0；
2. 成功率 Wilson 下界 ≥ 基线成功率 − `margin`（不能显著变差）；
3. 回放平均误差 ≤ 基线 × (1 + `replay_tol`)（有基线时）；
4. P99 延迟 ≤ 控制周期 × 0.8。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


@dataclass
class EvalReport:
    successes: int
    trials: int
    safety_events: int
    replay_mean_err: float | None = None
    replay_max_err: float | None = None
    p99_latency_s: float | None = None
    period_s: float | None = None
    per_condition: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return self.successes / self.trials if self.trials else 0.0

    def to_dict(self) -> dict[str, Any]:
        lo, hi = wilson(self.successes, self.trials)
        return {
            **self.__dict__,
            "rate": round(self.rate, 4),
            "wilson": [round(lo, 4), round(hi, 4)],
        }


@dataclass(frozen=True)
class GateConfig:
    margin: float = 0.05
    replay_tol: float = 0.2
    latency_fraction: float = 0.8
    min_trials: int = 20


def gate(
    cand: EvalReport, baseline: EvalReport | Mapping[str, Any] | None, cfg: GateConfig | None = None
) -> tuple[bool, list[str]]:
    c = cfg or GateConfig()
    why: list[str] = []
    if cand.trials < c.min_trials:
        why.append(f"试验次数 {cand.trials} < {c.min_trials}")
    if cand.safety_events:
        why.append(f"安全事件 {cand.safety_events} 次（必须为 0）")
    base_rate = None
    base_replay = None
    if isinstance(baseline, EvalReport):
        base_rate, base_replay = baseline.rate, baseline.replay_mean_err
    elif isinstance(baseline, Mapping):
        base_rate, base_replay = baseline.get("rate"), baseline.get("replay_mean_err")
    lo, _ = wilson(cand.successes, cand.trials)
    if base_rate is not None and lo < float(base_rate) - c.margin:
        why.append(f"成功率下界 {lo:.3f} < 基线 {float(base_rate):.3f} − {c.margin}")
    if (
        base_replay
        and cand.replay_mean_err is not None
        and cand.replay_mean_err > float(base_replay) * (1 + c.replay_tol)
    ):
        why.append(f"回放误差 {cand.replay_mean_err:.4f} > 基线 × {1 + c.replay_tol:.2f}")
    if (
        cand.p99_latency_s is not None
        and cand.period_s is not None
        and cand.p99_latency_s > cand.period_s * c.latency_fraction
    ):
        why.append(
            f"P99 延迟 {cand.p99_latency_s * 1000:.1f} ms 超过周期的 {c.latency_fraction:.0%}"
        )
    return not why, why
