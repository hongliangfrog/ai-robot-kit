#!/usr/bin/env python3
"""统一训练入口（docs/history/model-lifecycle-plan.md M1 / M2）：训练规格 → 训练 → 训练卡片。

    python tools/train.py --spec configs/train/pick_act.yaml --out outputs/train/pick_act_v3 [--dry-run]

- 读取 `TrainSpec`（技能、策略类型、数据集与摘要、超参、种子、目标硬件）；
- 校验数据集清单存在、摘要一致（防止"训练用的不是你以为的那份数据"）；
- 按策略类型分派：
  - `act` / `smolvla` / `diffusion` → LeRobot 训练（`tools/train_lerobot.py`，需要 PyTorch）；
  - `mlp_student` → numpy 蒸馏学生（`tools/model_pipeline.py distill`）；
- 结束后写 `train_card.json`（环境、代码版本、依赖锁哈希、指标、产物哈希）；注册前 `TrainCard.ready_for_registry()`。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))


def _dataset_digest(path: Path) -> str:
    d = json.loads(path.read_text(encoding="utf-8"))
    return str(d.get("digest") or hashlib.sha256(path.read_bytes()).hexdigest()[:16])


def main(argv: list[str] | None = None) -> int:
    from emb_policies.training import TrainCard, TrainSpec, environment

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default=time.strftime("%Y%m%d.%H%M"))
    ap.add_argument("--dry-run", action="store_true", help="只校验规格与数据集，打印要执行的命令")
    a = ap.parse_args(argv)

    spec = TrainSpec.load(a.spec)
    ds = Path(spec.dataset)
    if not ds.is_absolute():
        ds = ROOT / ds
    if not ds.is_file():
        print(f"数据集清单不存在：{ds}", file=sys.stderr)
        return 2
    got = _dataset_digest(ds)
    if got != spec.dataset_digest:
        print(
            f"数据集摘要不一致：规格 {spec.dataset_digest}，实际 {got}（数据集被改过？）",
            file=sys.stderr,
        )
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = environment(ROOT)
    if spec.policy_type in ("act", "smolvla", "diffusion"):
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "train_lerobot.py"),
            "--policy",
            spec.policy_type,
            "--dataset-manifest",
            str(ds),
            "--out",
            str(out),
            "--seed",
            str(spec.seed),
        ]
        cmd += [f"--{k.replace('_', '-')}={v}" for k, v in spec.hyper.items()]
        artifact = out / "pretrained_model" / "model.safetensors"
    elif spec.policy_type == "mlp_student":
        data = spec.hyper.get("data")
        if not data:
            print("mlp_student 需要 hyper.data（X_Y.npz）", file=sys.stderr)
            return 2
        cmd = [
            sys.executable,
            str(ROOT / "tools" / "model_pipeline.py"),
            "distill",
            "--data",
            str(data),
            "--hidden",
            str(spec.hyper.get("hidden", "256,256")),
            "--epochs",
            str(spec.hyper.get("epochs", 200)),
            "--horizon",
            str(spec.hyper.get("horizon", 0)),
            "--seed",
            str(spec.seed),
            "--out",
            str(out / "model.npz"),
        ]
        artifact = out / "model.npz"
    else:
        print(f"{spec.policy_type} 不需要训练", file=sys.stderr)
        return 2
    print("执行：" + " ".join(cmd))
    if a.dry_run:
        return 0
    if env.get("git_dirty"):
        print(
            "警告：工作区有未提交改动，训练卡片会标记为不可复现，注册表将拒绝该模型",
            file=sys.stderr,
        )
    t0 = time.time()
    rc = subprocess.call(cmd)
    card = TrainCard(spec, a.version, env, {"returncode": rc, "wall_s": round(time.time() - t0, 1)})
    if artifact.is_file():
        card.artifact_sha256 = hashlib.sha256(artifact.read_bytes()).hexdigest()
    card.save(out / "train_card.json")
    print(f"训练卡片：{out / 'train_card.json'}；注册前还需要：{card.ready_for_registry() or '无'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
