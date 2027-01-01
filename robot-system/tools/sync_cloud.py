#!/usr/bin/env python3
"""数据 / checkpoint 同步（方案 7.2、9.2）：云端训练前推数据，训练后拉回需要的产物。

    # 推数据集到 HF Hub（私有），训练配置引用 repo_id + revision
    python3 tools/sync_cloud.py push-dataset --local $EMB_DATA_DIR/lerobot/sim_pick_v1 --repo <user>/sim_pick_v1 --private

    # 用 rsync 在本机与云主机之间同步（只拉最优 / 最终 checkpoint，方案 9.2）
    python3 tools/sync_cloud.py pull-run --host user@cloud --remote /data/runs/act_sim_pickplace \\
        --local $EMB_DATA_DIR/runs/act_sim_pickplace --only last,best

    # 备份采集数据到备份盘（3-2-1 原则）
    python3 tools/sync_cloud.py backup --src $EMB_DATA_DIR/episodes --dst /mnt/backup/emb_episodes

**会向外部发送数据**：push-dataset 上传到 HF Hub，pull-run / backup 通过 rsync 传输。所有命令默认 `--dry-run`
只打印将要执行的操作，加 `--yes` 才真正执行。HF token 从环境变量 `HF_TOKEN` 读取。
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], yes: bool) -> int:
    print(("执行：" if yes else "[dry-run] ") + shlex.join(cmd))
    return subprocess.call(cmd) if yes else 0


def cmd_push_dataset(a: argparse.Namespace) -> int:
    local = Path(a.local)
    if not local.is_dir():
        print(f"本地数据集不存在：{local}", file=sys.stderr)
        return 1
    if not a.yes:
        print(f"[dry-run] 将上传 {local} → HF Hub {a.repo}（{'私有' if a.private else '公开'}）")
        return 0
    if not os.environ.get("HF_TOKEN"):
        print("环境变量 HF_TOKEN 未设置", file=sys.stderr)
        return 1
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="dataset", private=a.private, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(local), repo_id=a.repo, repo_type="dataset", commit_message=a.message
    )
    print(f"已上传：{info}")
    return 0


def cmd_pull_run(a: argparse.Namespace) -> int:
    if shutil.which("rsync") is None:
        print("需要 rsync", file=sys.stderr)
        return 1
    Path(a.local).mkdir(parents=True, exist_ok=True)
    only = [s for s in a.only.split(",") if s]
    includes = [f"--include=checkpoints/{s}/***" for s in only] if only else []
    cmd = [
        "rsync", "-avz", "--partial",
        "--include=*.json", "--include=*.yaml", "--include=checkpoints/",
        *includes,
        *(["--exclude=checkpoints/*"] if only else []),
        f"{a.host}:{a.remote.rstrip('/')}/", f"{a.local.rstrip('/')}/",
    ]  # fmt: skip
    return _run(cmd, a.yes)


def cmd_backup(a: argparse.Namespace) -> int:
    if shutil.which("rsync") is None:
        print("需要 rsync", file=sys.stderr)
        return 1
    # 不加 --delete：备份只增不删，误删源数据时备份仍在
    cmd = [
        "rsync",
        "-a",
        "--partial",
        "--exclude=*.tmp/",
        f"{a.src.rstrip('/')}/",
        f"{a.dst.rstrip('/')}/",
    ]
    return _run(cmd, a.yes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push-dataset")
    p.add_argument("--local", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--private", action="store_true")
    p.add_argument("--message", default="update dataset")
    p.set_defaults(func=cmd_push_dataset)
    p = sub.add_parser("pull-run")
    p.add_argument("--host", required=True)
    p.add_argument("--remote", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--only", default="last", help="只拉这些 checkpoint（逗号分隔），空 = 全部")
    p.set_defaults(func=cmd_pull_run)
    p = sub.add_parser("backup")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.set_defaults(func=cmd_backup)
    for sp in sub.choices.values():
        sp.add_argument("--yes", action="store_true", help="真正执行（默认只打印）")
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
