#!/usr/bin/env python3
"""模型全链路工具（docs/history/model-lifecycle-plan.md）：蒸馏 → 量化 → 一致性 → 基准 → 打包 → 校验。

    python tools/model_pipeline.py distill  --data X_Y.npz --hidden 256,256 --out outputs/student.npz
    python tools/model_pipeline.py quantize --model outputs/student.npz --calib X_Y.npz --out outputs/student_int8.npz
    python tools/model_pipeline.py parity   --model outputs/student.npz --quantized outputs/student_int8.npz --calib X_Y.npz
    python tools/model_pipeline.py bench    --model outputs/student.npz --period 0.2
    python tools/model_pipeline.py package  --model outputs/student.npz --card card.json --skill pick --version 1.2.0 \
                                            --out outputs/pick-1.2.0.embm
    python tools/model_pipeline.py verify   --package outputs/pick-1.2.0.embm

`X_Y.npz`：`X`（N×d 特征）、`Y`（N×(horizon·n_act) 教师动作）；由 `emb_policies.distill.label_with_teacher` 生成。
签名密钥从环境变量 `EMB_MODEL_KEY` 读取。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))


def _key() -> bytes:
    k = os.environ.get("EMB_MODEL_KEY", "").encode()
    if len(k) < 16:
        raise SystemExit("环境变量 EMB_MODEL_KEY 未设置或太短（至少 16 字节）")
    return k


def cmd_distill(a: argparse.Namespace) -> int:
    from emb_policies.distill import MLP, horizon_weights

    d = np.load(a.data)
    X, Y = d["X"], d["Y"]
    n = len(X)
    rng = np.random.default_rng(a.seed)
    idx = rng.permutation(n)
    nv = max(1, int(n * 0.1))
    va, tr = idx[:nv], idx[nv:]
    hidden = tuple(int(h) for h in a.hidden.split(",") if h)
    m = MLP((X.shape[1], *hidden, Y.shape[1]), seed=a.seed)
    w = (
        horizon_weights(a.horizon, Y.shape[1] // a.horizon)
        if a.horizon and Y.shape[1] % a.horizon == 0
        else None
    )
    hist = m.fit(X[tr], Y[tr], a.epochs, a.lr, step_weights=w, val=(X[va], Y[va]))
    m.save(a.out)
    rep = {
        "train_loss": hist["train"][-1],
        "val_mse": hist["val"][-1],
        "params": int(sum(W.size for W in m.W)),
    }
    print(json.dumps(rep, indent=1))
    return 0


def cmd_quantize(a: argparse.Namespace) -> int:
    from emb_policies.distill import MLP
    from emb_policies.quantize import QuantizedMLP

    m = MLP.load(a.model)
    X = np.load(a.calib)["X"]
    q = QuantizedMLP.from_mlp(m, X[: a.calib_n])
    q.save(a.out)
    fp32 = sum(W.nbytes + b.nbytes for W, b in zip(m.W, m.b))
    print(
        json.dumps(
            {
                "fp32_bytes": int(fp32),
                "int8_bytes": q.size_bytes(),
                "ratio": round(fp32 / q.size_bytes(), 2),
            }
        )
    )
    return 0


def cmd_parity(a: argparse.Namespace) -> int:
    from emb_policies.distill import MLP
    from emb_policies.parity import ParityThresholds, check
    from emb_policies.quantize import QuantizedMLP

    m = MLP.load(a.model)
    q = QuantizedMLP.load(a.quantized)
    X = np.load(a.calib)["X"]
    rep = check(m, q, list(X[-a.n :]), ParityThresholds(a.max_abs, a.mean_abs))
    print(json.dumps(rep.to_dict(), indent=1))
    return 0 if rep.passed else 1


def cmd_bench(a: argparse.Namespace) -> int:
    from emb_policies.benchmark import run
    from emb_policies.distill import MLP

    m = MLP.load(a.model)
    x = np.zeros((1, m.sizes[0]), np.float32)
    rep = run(lambda: m(x), a.iterations, budget_s=a.period)
    print(json.dumps(rep.to_dict(), indent=1))
    return 0 if rep.realtime_ok in (True, None) else 1


def cmd_package(a: argparse.Namespace) -> int:
    from emb_policies.model_package import build

    card = json.loads(Path(a.card).read_text(encoding="utf-8"))
    card["artifact_sha256"] = hashlib.sha256(Path(a.model).read_bytes()).hexdigest()
    tmp = Path(a.out).with_suffix(".card.json")
    tmp.write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    spec = {"input_dim": None, "horizon": a.horizon}
    out = build(a.out, a.name or a.skill, a.skill, a.version, a.format, a.model, spec, tmp, _key())
    tmp.unlink(missing_ok=True)
    print(f"已打包 {out}")
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    from emb_policies.model_package import verify

    ok, errs, manifest = verify(a.package, _key())
    print(
        json.dumps(
            {
                "ok": ok,
                "errors": errs,
                "name": manifest.get("name"),
                "version": manifest.get("version"),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("distill")
    p.add_argument("--data", required=True)
    p.add_argument("--hidden", default="256,256")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_distill)
    p = sub.add_parser("quantize")
    p.add_argument("--model", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--calib-n", type=int, default=512)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_quantize)
    p = sub.add_parser("parity")
    p.add_argument("--model", required=True)
    p.add_argument("--quantized", required=True)
    p.add_argument("--calib", required=True)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--max-abs", type=float, default=0.02)
    p.add_argument("--mean-abs", type=float, default=0.005)
    p.set_defaults(func=cmd_parity)
    p = sub.add_parser("bench")
    p.add_argument("--model", required=True)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--period", type=float, default=None)
    p.set_defaults(func=cmd_bench)
    p = sub.add_parser("package")
    p.add_argument("--model", required=True)
    p.add_argument("--card", required=True)
    p.add_argument("--skill", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--format", default="npz_mlp")
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_package)
    p = sub.add_parser("verify")
    p.add_argument("--package", required=True)
    p.set_defaults(func=cmd_verify)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
