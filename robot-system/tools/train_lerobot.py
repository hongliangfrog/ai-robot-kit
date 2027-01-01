#!/usr/bin/env python3
"""LeRobot 训练的薄封装（S3）：训练本身交给 LeRobot 官方脚本（方案 8.1.2 B 类，不重写），
这里负责**可追溯性**：训练前把数据集版本、划分、配置、commit 写进产物目录。

    python3 tools/train_lerobot.py --policy act --dataset-repo-id local/sim_pick_v1 \\
        --dataset-root $EMB_DATA_DIR/lerobot/sim_pick_v1 --split $EMB_DATA_DIR/splits/sim_pick_v1.json \\
        --out $EMB_DATA_DIR/runs/act_sim_pickplace --steps 50000 --batch-size 8 -- --policy.device=cuda

`--` 之后的参数原样传给 LeRobot 训练脚本。`--dry-run` 只写 `provenance.json` 并打印命令。

产物布局：`<out>/provenance.json`（本工具写）、`<out>/train/`（LeRobot 的 output_dir，
权重在 `train/checkpoints/last/pretrained_model`）。LeRobot 要求 output_dir 事先不存在，所以分开放。

已在 lerobot 0.6.1 上核对（2026-10-29，learning-deploy-plan A6）：入口 `lerobot.scripts.lerobot_train`
（经 `tools/lerobot_train_shim.py` 调用，修数据读取的性能问题）；
`--policy.push_to_hub=false` 时不需要 `--policy.repo_id`。数据集里只放训练集（tools/export_lerobot.py），
所以 `--split` 只记进 provenance，不再传给 LeRobot。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# HuggingFace 缓存（datasets 会把 parquet 转成 arrow 缓存，几 GB）跟数据放在一起（$EMB_DATA_DIR/hf_cache），
# 不落到 ~/.cache：2026-10-30 一次写了 2.2 GB 到系统盘，导致别的仓库的磁盘预检失败
os.environ.setdefault(
    "HF_HOME", str(Path(os.environ.get("EMB_DATA_DIR", str(Path.home() / "emb_data"))) / "hf_cache")
)

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else ""


def _versions(*names: str) -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = ""
    return out


def _train_command(a: argparse.Namespace, extra: list[str]) -> list[str]:
    return [
        sys.executable,
        str(
            ROOT / "tools" / "lerobot_train_shim.py"
        ),  # = lerobot.scripts.lerobot_train + 数据读取补丁
        f"--policy.type={a.policy}",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id={a.dataset_repo_id}",
        f"--dataset.root={a.dataset_root}",
        f"--output_dir={Path(a.out) / 'train'}",
        f"--steps={a.steps}",
        f"--batch_size={a.batch_size}",
        f"--seed={a.seed}",
        *extra,
    ]


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in raw:
        i = raw.index("--")
        raw, extra = raw[:i], raw[i + 1 :]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", default="act", choices=["act", "diffusion", "smolvla"])
    ap.add_argument("--dataset-repo-id", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--dataset-revision", default="", help="HF Hub revision（本地数据集留空）")
    ap.add_argument("--split", default="", help="emb data-check --split 生成的划分文件")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(raw)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = _train_command(a, extra)
    provenance: dict[str, Any] = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "--short=12", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "uv_lock_sha256": _sha256(ROOT / "uv.lock"),
        "train_requirements_sha256": _sha256(ROOT / "tools" / "requirements-train.txt"),
        "versions": _versions("torch", "lerobot", "numpy"),
        "policy": a.policy,
        "dataset": {
            "repo_id": a.dataset_repo_id,
            "root": a.dataset_root,
            "revision": a.dataset_revision,
            # 数据集指纹：LeRobot 元数据 + 本项目导出记录（含 episode ID 列表）；数据集丢了也能核对是不是同一份
            "info_sha256": _sha256(Path(a.dataset_root) / "meta" / "info.json"),
            "stats_sha256": _sha256(Path(a.dataset_root) / "meta" / "stats.json"),
            "emb_export_sha256": _sha256(Path(a.dataset_root) / "emb_export.json"),
        },
        "split_file": a.split,
        "split_sha256": _sha256(Path(a.split)) if a.split else "",
        "steps": a.steps,
        "batch_size": a.batch_size,
        "seed": a.seed,
        "command": shlex.join(cmd),
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(provenance["command"])
    if a.dry_run:
        return 0
    if provenance["git_dirty"]:
        print("警告：工作区有未提交的改动，训练结果与 commit 不能一一对应", file=sys.stderr)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
