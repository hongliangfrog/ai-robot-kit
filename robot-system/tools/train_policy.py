#!/usr/bin/env python3
"""可复现训练入口（模型全链路 M1 / M2）：校验训练配置 → 固定种子 → 调用后端训练 → 训练卡。

    python tools/train_policy.py --spec configs/train/act_pick.yaml --out outputs/train/act_pick [--dry-run]

- 配置先经 `TrainSpec.validate`（数据集 digest 必填、显存估计、学习率范围）；
- 后端：`lerobot`（ACT / Diffusion / SmolVLA / π0，调用 `tools/train_lerobot.py`）或 `mlp_student`（numpy，本机可跑）；
- 产物目录：`spec.json`、`training_card.json`、后端输出；训练卡含配置指纹、数据集、git 版本、硬件、耗时。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))


def _git_rev() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem-gb", type=float, default=6.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    import yaml

    from emb_policies.training import TrainSpec, training_card

    spec = TrainSpec.from_dict(yaml.safe_load(Path(a.spec).read_text(encoding="utf-8")))
    errs = spec.validate(a.gpu_mem_gb if spec.device.startswith("cuda") else None)
    for e in errs:
        print(f"✗ {e}", file=sys.stderr)
    if errs:
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(
        json.dumps(spec.__dict__, ensure_ascii=False, indent=1, default=str), "utf-8"
    )
    print(f"配置指纹 {spec.fingerprint()}；数据集 {spec.dataset_version}（{spec.dataset_digest}）")
    t0 = time.time()
    metrics: dict[str, object] = {}
    if spec.policy == "mlp_student":
        import numpy as np

        from emb_policies.distill import MLPStudent

        x = np.load(spec.extra["x"])
        y = np.load(spec.extra["y"])
        if a.dry_run:
            print(f"[dry-run] 学生 MLP：x {x.shape}，y {y.shape}")
            return 0
        np.random.seed(spec.seed)
        s = MLPStudent(
            x.shape[1],
            y.shape[1],
            y.shape[2],
            tuple(spec.extra.get("hidden", (256, 256))),
            spec.seed,
        )
        hist = s.fit(
            x, y, epochs=int(spec.extra.get("epochs", 100)), batch=spec.batch_size, lr=spec.lr
        )
        s.save(out / "student.npz")
        metrics = {"val_loss": hist["val"][-1] if hist["val"] else None, "epochs": len(hist["val"])}
    else:
        if spec.policy not in ("act", "diffusion", "smolvla"):
            print(
                f"✗ tools/train_lerobot.py 只支持 act / diffusion / smolvla，当前 {spec.policy}",
                file=sys.stderr,
            )
            return 2
        if "dataset_root" not in spec.extra:
            print("✗ LeRobot 训练需要 dataset_root（LeRobotDataset 本地目录）", file=sys.stderr)
            return 2
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "train_lerobot.py"),
            "--policy",
            spec.policy,
            "--dataset-repo-id",
            str(spec.extra.get("dataset_repo", spec.dataset_version)),
            "--dataset-root",
            str(spec.extra["dataset_root"]),
            "--out",
            str(out / "lerobot"),
            "--steps",
            str(spec.steps),
            "--batch-size",
            str(spec.batch_size),
            "--seed",
            str(spec.seed),
        ]
        if spec.extra.get("split"):
            cmd += ["--split", str(spec.extra["split"])]
        print(("[dry-run] " if a.dry_run else "执行：") + " ".join(cmd))
        if a.dry_run:
            return 0
        rc = subprocess.call(cmd)
        metrics = {"returncode": rc}
        if rc != 0:
            return rc
    card = training_card(spec, metrics, t0, _git_rev())
    (out / "training_card.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=1, default=str), "utf-8"
    )
    print(f"✓ 训练卡 {out / 'training_card.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
