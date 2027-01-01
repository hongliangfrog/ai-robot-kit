"""评测回归对比：当前报告 vs 基线报告（方案 8.0.8，ADR-0012）。

判定规则：
- 成功率回归：某条件成功率下降 ≥ `max_rate_drop`，**且** Fisher 精确检验 p < `alpha`。
  两个条件都满足才算显著回归，避免小样本噪声误报。
- 延迟回归：推理 P95 上升比例 ≥ `max_latency_increase`（且基线 P95 ≥ `min_latency_ms`，避免微秒级噪声）。
- 协议指纹不同：两份报告不可比，直接报告为"不可比"。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from emb_eval.report import EvalReport
from emb_eval.stats import fisher_exact_two_sided


@dataclass(frozen=True)
class RegressionThresholds:
    max_rate_drop: float = 0.10
    alpha: float = 0.05
    max_latency_increase: float = 0.20
    min_latency_ms: float = 1.0


@dataclass(frozen=True)
class ConditionDelta:
    name: str
    baseline_rate: float
    current_rate: float
    p_value: float
    regressed: bool

    @property
    def delta(self) -> float:
        return self.current_rate - self.baseline_rate


@dataclass
class RegressionResult:
    comparable: bool
    conditions: list[ConditionDelta] = field(default_factory=list)
    latency_p95_baseline_ms: float = math.nan
    latency_p95_current_ms: float = math.nan
    latency_regressed: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def regressed(self) -> bool:
        return (
            (not self.comparable)
            or self.latency_regressed
            or any(c.regressed for c in self.conditions)
        )

    def render_markdown(self) -> str:
        lines = ["## 与基线对比", ""]
        if not self.comparable:
            lines.append("**两份报告不可比**：" + "；".join(self.notes))
            return "\n".join(lines) + "\n"
        lines += ["| 条件 | 基线 | 当前 | 变化 | p 值 | 回归 |", "|---|---|---|---|---|---|"]
        for c in self.conditions:
            mark = "是" if c.regressed else "否"
            lines.append(
                f"| {c.name} | {c.baseline_rate:.1%} | {c.current_rate:.1%} | {c.delta:+.1%} "
                f"| {c.p_value:.3f} | {mark} |"
            )
        lines += [
            "",
            f"- 推理延迟 P95：{self.latency_p95_baseline_ms:.2f} ms → {self.latency_p95_current_ms:.2f} ms"
            + ("（**回归**）" if self.latency_regressed else ""),
        ]
        lines += [f"- {n}" for n in self.notes]
        return "\n".join(lines) + "\n"


def compare(
    current: EvalReport, baseline: EvalReport, thresholds: RegressionThresholds | None = None
) -> RegressionResult:
    th = thresholds or RegressionThresholds()
    if current.protocol_fingerprint != baseline.protocol_fingerprint:
        return RegressionResult(
            comparable=False,
            notes=[
                f"协议指纹不同（当前 {current.protocol_fingerprint}，基线 {baseline.protocol_fingerprint}）"
            ],
        )
    result = RegressionResult(comparable=True)
    for cur in current.conditions:
        base = baseline.condition(cur.name)
        if base is None:
            result.notes.append(f"基线中没有条件 {cur.name}")
            continue
        p = fisher_exact_two_sided(
            cur.success.successes, cur.success.trials, base.success.successes, base.success.trials
        )
        drop = base.success.rate - cur.success.rate
        regressed = drop >= th.max_rate_drop - 1e-12 and p < th.alpha
        result.conditions.append(
            ConditionDelta(cur.name, base.success.rate, cur.success.rate, p, regressed)
        )
    b95 = float(baseline.latency_ms.get("p95_ms", math.nan))
    c95 = float(current.latency_ms.get("p95_ms", math.nan))
    result.latency_p95_baseline_ms = b95
    result.latency_p95_current_ms = c95
    if math.isfinite(b95) and math.isfinite(c95) and b95 >= th.min_latency_ms:
        result.latency_regressed = (c95 - b95) / b95 >= th.max_latency_increase
    return result
