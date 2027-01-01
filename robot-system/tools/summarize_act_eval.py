#!/usr/bin/env python3
"""汇总 ACT 闭环评测（tools/run_act_eval.sh 的输出）为 Markdown 表和 JSON（learning-deploy-plan B8 / C）。

    python tools/summarize_act_eval.py [--root outputs/act_eval] [--json docs/experiments/act_eval_summary.json]

每个评测的每个条件一行：成功数 / 次数、Wilson 95% 区间、失败原因分布、策略调用耗时 p50 / p99（来自 report.json）。\n闭环里策略按 loop.policy_period_s 调用，耗时含前后处理；纯推理延迟见 tools/deploy_matrix.py bench。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))


ORDER = [
    "expert",
    "expert_dr_light",
    "act",
    "act_dr_light",
    "act_exec_full_chunk",
    "act_temporal_ensemble",
    "onnx_python_fp32",
    "cpp_fp32",
    "cpp_int8_dynamic",
    "cpp_int8_static_minmax",
    "cpp_int8_static_entropy",
    "cpp_int8_static_percentile",
    "cpp_int8_conv_only",
    "cpp_int8_matmul_only",
    "cpp_int8_static_minmax_ma",
    "cpp_int8_conv_only_ma",
    "data_50_20k",
    "data_150_20k",
    "data_417_20k",
]


def _load(d: Path) -> dict[str, Any] | None:
    rep = d / "report.json"
    if not rep.is_file():
        return None
    r = json.loads(rep.read_text())
    conds = {
        c["name"]: {
            "successes": c["successes"],
            "trials": c["trials"],
            "rate": c["rate"],
            "ci95": [c["ci95_low"], c["ci95_high"]],
            "failures": dict(c.get("failure_reasons") or {}),
            "mean_duration_s": c.get("mean_duration_s"),
        }
        for c in r["conditions"]
    }
    lat = r.get("latency_ms") or {}
    return {
        "conditions": conds,
        "latency_ms": {k: lat.get(k) for k in ("count", "mean_ms", "p50_ms", "p99_ms")},
        "commit": (r.get("metadata") or {}).get("git_commit", ""),
        "config_hash": (r.get("metadata") or {}).get("config_hash", ""),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT / "outputs" / "act_eval"))
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    root = Path(a.root)
    names = [n for n in ORDER if (root / n).is_dir()] + sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name not in ORDER
    )
    out: dict[str, Any] = {}
    print("| 评测 | 条件 | 成功率（Wilson 95%） | 失败原因 | 推理 p50 / p99 (ms) |")
    print("|---|---|---|---|---|")
    for n in names:
        s = _load(root / n)
        if s is None:
            continue
        out[n] = s
        for c, v in s["conditions"].items():
            fails = "、".join(
                f"{k} {n_}" for k, n_ in sorted(v["failures"].items(), key=lambda x: -x[1])
            )
            lat = s["latency_ms"]
            lat_s = (
                f"{lat['p50_ms']:.1f} / {lat['p99_ms']:.1f}"
                if lat.get("p50_ms") is not None
                else "—"
            )
            print(
                f"| {n} | {c} | {v['rate']:.1%} [{v['ci95'][0]:.1%}, {v['ci95'][1]:.1%}] "
                f"({v['successes']}/{v['trials']}) | {fails or '—'} | {lat_s} |"
            )
    if a.json:
        Path(a.json).write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
