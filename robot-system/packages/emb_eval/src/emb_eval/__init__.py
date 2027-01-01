"""emb_eval：评测协议、执行、统计、报告、回归对比（ADR-0012）。"""

from __future__ import annotations

from emb_eval.protocol import Condition, EvalProtocol, Trial
from emb_eval.regression import RegressionResult, RegressionThresholds, compare
from emb_eval.report import REPORT_VERSION, EvalReport, render_markdown, summarize, write_report
from emb_eval.runner import EvalRun, EvalRunner, TrialResult
from emb_eval.stats import (
    LatencyStats,
    Proportion,
    fisher_exact_two_sided,
    latency_stats,
    wilson_interval,
)
from emb_eval.tasks import SimReachTask, TaskEnv

__all__ = [
    "REPORT_VERSION",
    "Condition",
    "EvalProtocol",
    "EvalReport",
    "EvalRun",
    "EvalRunner",
    "LatencyStats",
    "Proportion",
    "RegressionResult",
    "RegressionThresholds",
    "SimReachTask",
    "TaskEnv",
    "Trial",
    "TrialResult",
    "compare",
    "fisher_exact_two_sided",
    "latency_stats",
    "render_markdown",
    "summarize",
    "wilson_interval",
    "write_report",
]
