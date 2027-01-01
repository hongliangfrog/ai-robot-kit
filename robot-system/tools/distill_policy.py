#!/usr/bin/env python3
"""策略蒸馏（模型全链路 M4）：教师标注 → 训练 numpy MLP 学生 → 基准 → 打包签名。

    # 教师标签已离线生成（x: (N, in_dim) 观测特征；y: (N, T, D) 教师动作块）
    EMB_MODEL_KEY=... python tools/distill_policy.py --x teacher_x.npy --y teacher_y.npy \
        --name pick_student --version 1.0.0 --skill pick --dataset-digest <digest> --out outputs/pkg

教师标注本身（跑大模型）用 `emb_policies.distill.label_with_teacher`，在有 GPU 的机器上完成。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))

import numpy as np


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--x", required=True)
    ap.add_argument("--y", required=True)
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--skill", required=True)
    ap.add_argument("--dataset-digest", default="")
    ap.add_argument("--deadline-ms", type=float, default=10.0)
    ap.add_argument("--key-env", default="EMB_MODEL_KEY")
    ap.add_argument("--out", default="outputs/pkg")
    a = ap.parse_args(argv)

    from emb_policies import benchmark
    from emb_policies.distill import MLPStudent
    from emb_policies.model_package import build

    x, y = np.load(a.x), np.load(a.y)
    if y.ndim != 3 or len(x) != len(y):
        print("y 应为 (N, T, D) 且与 x 样本数一致", file=sys.stderr)
        return 2
    s = MLPStudent(x.shape[1], y.shape[1], y.shape[2], tuple(int(h) for h in a.hidden.split(",")))
    hist = s.fit(x, y, epochs=a.epochs, lr=a.lr)
    val = hist["val"][-1] if hist["val"] else float("nan")
    b = benchmark.run(
        lambda inp: s.predict(inp),
        lambda i: x[i % len(x)],
        n=200,
        warmup=20,
        deadline_s=a.deadline_ms / 1000,
    )
    passed, detail = b.verdict()
    print(f"学生验证损失 {val:.5f}；基准 {detail}")
    key = os.environ.get(a.key_env, "").encode()
    if len(key) < 16:
        print(f"环境变量 {a.key_env} 未设置（签名密钥 ≥ 16 字节）", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as td:
        mp = s.save(Path(td) / "student.npz")
        card = Path(td) / "training_card.json"
        card.write_text(
            json.dumps({"loss_history": hist, "val_loss": val}, indent=1), encoding="utf-8"
        )
        pkg = build(
            a.out,
            a.name,
            a.version,
            a.skill,
            "npz_mlp",
            mp,
            key,
            spec={"in_dim": s.in_dim, "horizon": s.horizon, "act_dim": s.act_dim},
            extras={"training_card.json": card},
            meta={
                "dataset_digest": a.dataset_digest,
                "val_loss": val,
                "benchmark": {**b.to_dict(), "passed": passed, "detail": detail},
            },
        )
    print(f"✓ {pkg}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
