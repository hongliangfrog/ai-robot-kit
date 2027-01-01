#!/usr/bin/env python3
"""INT8 量化（模型全链路 M5）：ONNX 静态量化 或 numpy 学生模型的量化误差分析。

# ONNX（需要 onnxruntime）：校准数据是 npz，每个键是模型输入名，第一维是样本
python tools/quantize_policy.py onnx --model model.onnx --calib calib.npz --out model_int8.onnx --method entropy

# 学生 MLP：逐层敏感度 + 整体误差（不需要任何框架）
python tools/quantize_policy.py student --model student.npz --calib calib_x.npy --max-rad 0.02
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))

import numpy as np


def cmd_onnx(a: argparse.Namespace) -> int:
    from emb_policies.quantize import quantize_onnx_static

    with np.load(a.calib) as d:
        names = list(d.keys())
        n = min(len(d[k]) for k in names)
        feeds = [
            {k: d[k][i : i + 1].astype(np.float32) for k in names}
            for i in range(min(n, a.max_samples))
        ]
    out = quantize_onnx_static(
        a.model,
        a.out,
        feeds,
        per_channel=True,
        method=a.method,
        exclude_nodes=[s for s in a.exclude.split(",") if s],
    )
    print(f"✓ {out}（校准 {len(feeds)} 个样本，{a.method}）；下一步用 parity 对比浮点模型")
    return 0


def cmd_student(a: argparse.Namespace) -> int:
    from emb_policies.distill import MLPStudent
    from emb_policies.quantize import calibrate_mlp, quantized_mlp_forward, sensitivity

    s = MLPStudent.load(a.model)
    x = np.load(a.calib)
    ws = s.folded_weights()

    def fp(weights, inp):  # type: ignore[no-untyped-def]
        h = inp
        for i, (w, b) in enumerate(weights):
            h = h @ w + b
            if i < len(weights) - 1:
                h = np.maximum(h, 0.0)
        return h

    act = calibrate_mlp(ws, list(x[: a.max_samples]), a.method)
    ref = fp(ws, x)
    q = quantized_mlp_forward(ws, x, act)
    err = float(np.abs(q - ref).max())
    sens = sensitivity(ws, x, fp)
    rep = {"max_abs_error": err, "passed": err <= a.max_rad, "per_layer": sens, "act_scales": act}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0 if rep["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("onnx")
    p.add_argument("--model", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--method", default="percentile", choices=["max", "percentile", "entropy"])
    p.add_argument("--exclude", default="", help="保持浮点的节点名，逗号分隔（敏感层回退）")
    p.add_argument("--max-samples", type=int, default=300)
    p.set_defaults(func=cmd_onnx)
    p = sub.add_parser("student")
    p.add_argument("--model", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--method", default="percentile", choices=["max", "percentile", "entropy"])
    p.add_argument("--max-rad", type=float, default=0.02)
    p.add_argument("--max-samples", type=int, default=300)
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_student)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
