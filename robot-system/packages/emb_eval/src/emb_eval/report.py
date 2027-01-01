"""评测报告：按条件汇总成功率（Wilson 区间）、失败原因、延迟、安全统计（ADR-0012）。

`report.json` 是机器可读的正式结果（带 `report_version`），`report.md` 给人看。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from emb_core.errors import ConfigError
from emb_eval.runner import TrialResult
from emb_eval.stats import Proportion, latency_stats, wilson_interval

REPORT_VERSION = 1


@dataclass(frozen=True)
class ConditionSummary:
    name: str
    success: Proportion
    failure_reasons: Mapping[str, int]
    mean_duration_s: float
    p50_duration_s: float
    p95_duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "successes": self.success.successes,
            "trials": self.success.trials,
            "rate": self.success.rate,
            "ci95_low": self.success.low,
            "ci95_high": self.success.high,
            "failure_reasons": dict(self.failure_reasons),
            "mean_duration_s": self.mean_duration_s,
            "p50_duration_s": self.p50_duration_s,
            "p95_duration_s": self.p95_duration_s,
        }


@dataclass(frozen=True)
class EvalReport:
    experiment: str
    protocol_fingerprint: str
    conditions: tuple[ConditionSummary, ...]
    overall: Proportion
    latency_ms: Mapping[str, float]
    safety: Mapping[str, Any]
    planned_trials: int
    stopped_reason: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def condition(self, name: str) -> ConditionSummary | None:
        return next((c for c in self.conditions if c.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_version": REPORT_VERSION,
            "experiment": self.experiment,
            "protocol_fingerprint": self.protocol_fingerprint,
            "planned_trials": self.planned_trials,
            "completed_trials": self.overall.trials,
            "stopped_reason": self.stopped_reason,
            "overall": {
                "successes": self.overall.successes,
                "trials": self.overall.trials,
                "rate": self.overall.rate,
                "ci95_low": self.overall.low,
                "ci95_high": self.overall.high,
            },
            "conditions": [c.to_dict() for c in self.conditions],
            "latency_ms": dict(self.latency_ms),
            "safety": dict(self.safety),
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> EvalReport:
        version = d.get("report_version")
        if version != REPORT_VERSION:
            raise ConfigError(f"报告版本 {version!r} 与当前版本 {REPORT_VERSION} 不一致")
        conditions = tuple(
            ConditionSummary(
                name=str(c["name"]),
                success=wilson_interval(int(c["successes"]), int(c["trials"])),
                failure_reasons={
                    str(k): int(v) for k, v in dict(c.get("failure_reasons", {})).items()
                },
                mean_duration_s=_num(c.get("mean_duration_s")),
                p50_duration_s=_num(c.get("p50_duration_s")),
                p95_duration_s=_num(c.get("p95_duration_s")),
            )
            for c in d["conditions"]
        )
        o = d["overall"]
        return EvalReport(
            experiment=str(d.get("experiment", "")),
            protocol_fingerprint=str(d.get("protocol_fingerprint", "")),
            conditions=conditions,
            overall=wilson_interval(int(o["successes"]), int(o["trials"])),
            latency_ms={str(k): _num(v) for k, v in dict(d.get("latency_ms", {})).items()},
            safety=dict(d.get("safety", {})),
            planned_trials=int(d.get("planned_trials", o["trials"])),
            stopped_reason=str(d.get("stopped_reason", "")),
            metadata=dict(d.get("metadata", {})),
        )

    @staticmethod
    def load(path: str | Path) -> EvalReport:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"报告文件不存在：{p}")
        return EvalReport.from_dict(json.loads(p.read_text(encoding="utf-8")))


def _num(value: Any) -> float:
    """JSON 中的 null（写出时 NaN 被转成 null）读回为 NaN。"""
    return math.nan if value is None else float(value)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return math.nan
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summarize(
    results: Sequence[TrialResult],
    experiment: str,
    protocol_fingerprint: str,
    planned_trials: int | None = None,
    condition_order: Sequence[str] | None = None,
    stopped_reason: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> EvalReport:
    """汇总试验结果。`condition_order` 决定报告中的条件顺序（默认按首次出现）。"""
    order: list[str] = list(condition_order or [])
    for r in results:
        if r.condition not in order:
            order.append(r.condition)
    conditions = []
    for name in order:
        rs = [r for r in results if r.condition == name]
        durations = [r.duration_s for r in rs]
        failures = Counter(r.reason.split(":")[0] for r in rs if not r.success)
        conditions.append(
            ConditionSummary(
                name=name,
                success=wilson_interval(sum(r.success for r in rs), len(rs)),
                failure_reasons=dict(sorted(failures.items())),
                mean_duration_s=sum(durations) / len(durations) if durations else math.nan,
                p50_duration_s=_percentile(durations, 0.5),
                p95_duration_s=_percentile(durations, 0.95),
            )
        )
    latencies = [x for r in results for x in r.inference_latencies_s]
    reasons: Counter[str] = Counter()
    for r in results:
        reasons.update(r.safety_reasons)
    deployment = deployment_metrics(results)
    safety = {
        "clamped_steps": sum(r.safety_clamped for r in results),
        "estops": sum(r.safety_estops for r in results),
        "trials_with_estop": sum(1 for r in results if r.safety_estops > 0),
        "reasons": dict(sorted(reasons.items())),
        "timer_overruns": sum(r.timer_overruns for r in results),
    }
    return EvalReport(
        experiment=experiment,
        protocol_fingerprint=protocol_fingerprint,
        conditions=tuple(conditions),
        overall=wilson_interval(sum(r.success for r in results), len(results)),
        latency_ms=latency_stats(latencies).to_dict(),
        safety=safety,
        planned_trials=len(results) if planned_trials is None else int(planned_trials),
        stopped_reason=stopped_reason,
        metadata={**dict(metadata or {}), "deployment": deployment},
    )


def deployment_metrics(results: Sequence[TrialResult]) -> dict[str, float]:
    """方案第 9 节落地指标（真机阶段必须报告；仿真中同样计算，便于对照）。

    - `mtbf_trials`：平均故障间隔（按试验次数）= 试验数 / 故障数；故障 = 非人工判定的失败或中止
    - `intervention_rate`：人工干预次数 / 试验数（原因前缀 `intervention:`，或 info 中有干预原因）
    - `estop_rate`：发生安全急停的试验比例
    - `duration_p50_s` / `duration_p95_s`：成功试验的耗时分位数
    - `recovery_rate`：有过恢复尝试（info["recovery_attempts"] > 0）的试验中最终成功的比例
    """
    n = len(results)
    if n == 0:
        return {}
    failures = sum(1 for r in results if not r.success)
    interventions = sum(
        1
        for r in results
        if r.reason.startswith("intervention:") or "intervention_reason" in r.info
    )
    durations = [r.duration_s for r in results if r.success]
    recov = [r for r in results if float(r.info.get("recovery_attempts", 0)) > 0]
    return {
        "trials": float(n),
        # 无故障时记为试验数（下界），并用 failures=0 标明；避免写出非法 JSON 的 Infinity
        "mtbf_trials": float(n) / failures if failures else float(n),
        "failures": float(failures),
        "intervention_rate": interventions / n,
        "estop_rate": sum(1 for r in results if r.safety_estops > 0) / n,
        "duration_p50_s": _percentile(durations, 0.5),
        "duration_p95_s": _percentile(durations, 0.95),
        "recovery_trials": float(len(recov)),
        "recovery_rate": (sum(1 for r in recov if r.success) / len(recov))
        if recov
        else float("nan"),
    }


def _render_deployment(d: Mapping[str, Any]) -> list[str]:
    if not d:
        return []

    def f(key: str, pct: bool = False) -> str:
        v = float(d.get(key, math.nan))
        if math.isnan(v):
            return "n/a"
        if key == "mtbf_trials" and float(d.get("failures", 1)) == 0:
            return f"≥ {v:.0f}（无故障）"
        return f"{v:.1%}" if pct else f"{v:.2f}"

    return [
        "## 落地指标（方案第 9 节）",
        "",
        "| 平均故障间隔（次） | 人工干预率 | 急停率 | 成功耗时 P50 s | 成功耗时 P95 s | 恢复成功率 |",
        "|---|---|---|---|---|---|",
        f"| {f('mtbf_trials')} | {f('intervention_rate', True)} | {f('estop_rate', True)} "
        f"| {f('duration_p50_s')} | {f('duration_p95_s')} | {f('recovery_rate', True)} |",
        "",
    ]


def _fmt_ms(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.2f}"


def render_markdown(report: EvalReport) -> str:
    """生成人读的 Markdown 报告。"""
    lines = [
        f"# 评测报告：{report.experiment}",
        "",
        f"- 协议指纹：`{report.protocol_fingerprint}`",
        f"- 完成试验：{report.overall.trials} / {report.planned_trials}",
        f"- 总体成功率：{report.overall}",
    ]
    if report.stopped_reason:
        lines.append(f"- **提前停止**：{report.stopped_reason}")
    for key in ("git_commit", "config_hash", "policy", "robot"):
        if key in report.metadata:
            lines.append(f"- {key}：`{report.metadata[key]}`")
    lines += [
        "",
        "## 按条件",
        "",
        "| 条件 | 成功率 | 95% 置信区间 | 次数 | 平均耗时 s | P95 耗时 s | 失败原因 |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in report.conditions:
        reasons = "、".join(f"{k}×{v}" for k, v in c.failure_reasons.items()) or "-"
        lines.append(
            f"| {c.name} | {c.success.rate:.1%} | [{c.success.low:.1%}, {c.success.high:.1%}] "
            f"| {c.success.successes}/{c.success.trials} | {c.mean_duration_s:.2f} "
            f"| {c.p95_duration_s:.2f} | {reasons} |"
        )
    lat = report.latency_ms
    lines += [
        "",
        "## 推理延迟（ms）",
        "",
        "| 次数 | 平均 | P50 | P95 | P99 | 最大 |",
        "|---|---|---|---|---|---|",
        f"| {int(lat.get('count', 0))} | {_fmt_ms(lat.get('mean_ms', math.nan))} "
        f"| {_fmt_ms(lat.get('p50_ms', math.nan))} | {_fmt_ms(lat.get('p95_ms', math.nan))} "
        f"| {_fmt_ms(lat.get('p99_ms', math.nan))} | {_fmt_ms(lat.get('max_ms', math.nan))} |",
        "",
        "## 安全链",
        "",
        f"- 裁剪步数：{report.safety.get('clamped_steps', 0)}",
        f"- 急停次数：{report.safety.get('estops', 0)}（涉及 {report.safety.get('trials_with_estop', 0)} 次试验）",
        f"- 触发原因：{report.safety.get('reasons', {}) or '无'}",
        f"- 控制周期超时：{report.safety.get('timer_overruns', 0)}",
        "",
        *_render_deployment(report.metadata.get("deployment", {})),
        "> 20 次试验的 95% 置信区间宽度约 ±20 个百分点；关键对比建议每个条件 ≥ 50 次（方案 0.2.3）。",
        "",
    ]
    return "\n".join(lines)


def write_report(report: EvalReport, results: Sequence[TrialResult], out_dir: str | Path) -> Path:
    """写出 report.json、report.md、episodes.jsonl，返回目录。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(
            _finite(report.to_dict()),
            ensure_ascii=False,
            indent=2,
            default=_json_default,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    with (out / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(
                json.dumps(_finite(r.to_dict()), ensure_ascii=False, default=_json_default) + "\n"
            )
    return out


class ResultStreamWriter:
    """每次试验结束立即追加写入 `episodes.jsonl`（并 flush），评测中断也不丢已完成的结果。

    作为 `EvalRunner.run(on_trial=writer.write)` 使用；结束后 `write_report` 会用完整结果覆盖该文件。
    """

    def __init__(self, out_dir: str | Path) -> None:
        self.path = Path(out_dir) / "episodes.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")

    def write(self, result: TrialResult) -> None:
        self._f.write(
            json.dumps(_finite(result.to_dict()), ensure_ascii=False, default=_json_default) + "\n"
        )
        self._f.flush()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> ResultStreamWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_results(path: str | Path) -> list[TrialResult]:
    """读取 episodes.jsonl。"""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"试验记录文件不存在：{p}")
    return [
        TrialResult.from_dict(json.loads(line))
        for line in p.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _finite(value: Any) -> Any:
    """NaN / Inf → None，保证 report.json 是标准 JSON（其他语言的解析器能读）。"""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _json_default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)
