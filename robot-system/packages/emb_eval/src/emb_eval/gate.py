"""发布门禁（数据闭环 F9）：新模型 / 新版本上线前的统一判定。

输入三类证据：
1. 离线评测（`EvalRunner` 报告或 `(successes, trials)`）：新版本 Wilson 下界 ≥ 基线成功率 − `margin`；
2. 场景回归（`scenarios.summarize` 结果）：通过率 == 100%（或 ≥ `min_scenario_pass`），且之前通过的场景不能变失败；
3. 安全：安全事件数（急停、越限）== 0；影子模式分歧 P95 ≤ 阈值（可选）；
输出 `GateResult(passed, reasons, details)`，理由写成人能读懂的句子，存档到发布记录。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from emb_eval.scenarios import wilson


@dataclass(frozen=True)
class GateConfig:
    margin: float = 0.03
    min_trials: int = 30
    min_scenario_pass: float = 1.0
    max_safety_events: int = 0
    max_shadow_p95: float | None = 0.25


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def evaluate(
    candidate: tuple[int, int],
    baseline_rate: float | None = None,
    scenarios: Mapping[str, Any] | None = None,
    previous_scenarios: Mapping[str, bool] | None = None,
    safety_events: int = 0,
    shadow: Mapping[str, float] | None = None,
    config: GateConfig | None = None,
) -> GateResult:
    c = config or GateConfig()
    ok_n, n = candidate
    res = GateResult(True)
    lo, hi = wilson(ok_n, n)
    res.details["offline"] = {
        "successes": ok_n,
        "trials": n,
        "wilson": [round(lo, 4), round(hi, 4)],
        "baseline": baseline_rate,
    }
    if n < c.min_trials:
        res.passed = False
        res.reasons.append(f"离线评测试验数 {n} < {c.min_trials}，证据不足")
    if baseline_rate is not None and lo < baseline_rate - c.margin:
        res.passed = False
        res.reasons.append(f"成功率下界 {lo:.1%} 低于基线 {baseline_rate:.1%} − {c.margin:.0%}")
    if scenarios is not None:
        rate = float(scenarios.get("pass_rate", 0.0))
        res.details["scenarios"] = {"pass_rate": rate}
        if rate < c.min_scenario_pass:
            res.passed = False
            res.reasons.append(f"场景回归通过率 {rate:.0%} < {c.min_scenario_pass:.0%}")
        now = dict(scenarios.get("results") or {})
        if previous_scenarios:
            regressed = sorted(
                k for k, v in previous_scenarios.items() if v and now.get(k) is False
            )
            if regressed:
                res.passed = False
                res.reasons.append(f"之前通过的场景变失败：{', '.join(regressed)}")
            res.details["scenarios"]["regressed"] = regressed
    if safety_events > c.max_safety_events:
        res.passed = False
        res.reasons.append(f"安全事件 {safety_events} 次（允许 {c.max_safety_events}）")
    if shadow is not None and c.max_shadow_p95 is not None and shadow.get("n", 0):
        p95 = float(shadow.get("p95", 0.0))
        res.details["shadow"] = dict(shadow)
        if p95 > c.max_shadow_p95:
            res.passed = False
            res.reasons.append(f"影子模式分歧 P95 {p95:.3f} > {c.max_shadow_p95}")
    if res.passed:
        res.reasons.append("全部门禁通过")
    return res
