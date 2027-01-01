#!/usr/bin/env python3
"""把本项目的 episode 目录导出成本地 LeRobotDataset（learning-deploy-plan A6 / B3）。

    $EMB_TRAIN_PY tools/export_lerobot.py \\
        --episodes $EMB_DATA_DIR/episodes/living_room_v1 \\
        --split $EMB_DATA_DIR/splits/living_room_v1.json --subset train \\
        --repo-id local/living_room_v1_train --out $EMB_DATA_DIR/lerobot/living_room_v1_train

- 只导出划分文件（`emb data-check --split` 的输出）中 `--subset` 指定的那部分，训练集里不会混进测试 episode；
- 默认跳过专家失败的 episode（`meta.success` 为假），`--include-failures` 保留；
- 输出目录下另写 `emb_export.json`：来源目录、划分文件 sha256、导出的 episode ID（按数据集内顺序）、单位；
- 关节角默认按弧度导出（`--degrees` 改为度，与 LeRobot SO-101 真机数据一致）。策略配置的 `degrees` 要与此一致。

需要训练环境（tools/setup_train_env.sh）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

# HuggingFace 缓存（datasets 会把 parquet 转成 arrow 缓存，几 GB）跟数据放在一起（$EMB_DATA_DIR/hf_cache），
# 不落到 ~/.cache：2026-10-30 一次写了 2.2 GB 到系统盘，导致别的仓库的磁盘预检失败
os.environ.setdefault(
    "HF_HOME", str(Path(os.environ.get("EMB_DATA_DIR", str(Path.home() / "emb_data"))) / "hf_cache")
)

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))


def select_episode_ids(
    available: Sequence[str],
    split: Mapping[str, Any] | None,
    subset: str,
    is_success: Callable[[str], bool] | None,
    limit: int = 0,
) -> tuple[list[str], list[str]]:
    """要导出的 episode ID（按划分文件里的顺序）与被跳过的专家失败 ID。

    - `split` 为 None 时导出目录里的全部 episode（排序后）；
    - 划分文件里有、目录里没有的 ID → KeyError（数据不全时不能静默少导）；
    - `is_success` 为 None 时不过滤失败；`limit` > 0 时在过滤之后截断（冒烟用）。
    """
    have = set(available)
    ids = list(split["split"][subset]) if split is not None else sorted(have)
    missing = [i for i in ids if i not in have]
    if missing:
        raise KeyError(f"划分文件里的 episode 在目录中找不到：{missing[:5]}")
    skipped: list[str] = []
    if is_success is not None:
        skipped = [i for i in ids if not is_success(i)]
        bad = set(skipped)
        ids = [i for i in ids if i not in bad]
    if limit:
        ids = ids[:limit]
    return ids, skipped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", required=True, help="episode 根目录（每个子目录一条）")
    ap.add_argument("--split", default="", help="emb data-check --split 的输出；不给则导出全部")
    ap.add_argument("--subset", default="train", choices=["train", "val", "test"])
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--out", required=True, help="数据集目录（必须不存在）")
    ap.add_argument("--state-keys", default="", help="逗号分隔；默认取 episode 元数据的 state_keys")
    ap.add_argument("--degrees", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只导出前 N 条（冒烟用）")
    ap.add_argument("--include-failures", action="store_true", help="保留专家失败的 episode")
    ap.add_argument(
        "--videos",
        action="store_true",
        help="图像编码成视频（省盘，导出慢）；默认按 PNG 存进 parquet",
    )
    a = ap.parse_args(argv)

    from emb_data.episode import iter_episode_dirs, read_episode
    from emb_data.lerobot_export import export_episodes

    out = Path(a.out)
    if out.exists():
        print(f"输出目录已存在：{out}（LeRobotDataset.create 要求新目录）", file=sys.stderr)
        return 2
    dirs = {d.name: d for d in iter_episode_dirs(a.episodes)}
    split_sha = ""
    split: dict[str, Any] | None = None
    if a.split:
        raw = Path(a.split).read_bytes()
        split_sha = hashlib.sha256(raw).hexdigest()
        split = json.loads(raw)
    try:
        ids, skipped = select_episode_ids(
            sorted(dirs),
            split,
            a.subset,
            None
            if a.include_failures
            else (lambda i: bool(read_episode(dirs[i], load_images=False).meta.success)),
            a.limit,
        )
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if not ids:
        print("没有可导出的 episode", file=sys.stderr)
        return 2

    state_keys = tuple(k for k in a.state_keys.split(",") if k) or tuple(
        read_episode(dirs[ids[0]], load_images=False).meta.state_keys
    )
    ds = export_episodes(
        (read_episode(dirs[i]) for i in ids),
        repo_id=a.repo_id,
        root=out,
        state_keys=state_keys,
        degrees=a.degrees,
        use_videos=a.videos,
    )
    record = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": str(Path(a.episodes).resolve()),
        "split_file": str(Path(a.split).resolve()) if a.split else "",
        "split_sha256": split_sha,
        "subset": a.subset if a.split else "all",
        "episode_ids": ids,
        "skipped_failures": skipped,
        "state_keys": list(state_keys),
        "units": "deg" if a.degrees else "rad",
        "image_storage": "video" if a.videos else "png",
        "num_episodes": ds.meta.total_episodes,
        "num_frames": ds.meta.total_frames,
        "fps": ds.meta.fps,
    }
    (out / "emb_export.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(f"导出 {record['num_episodes']} 条、{record['num_frames']} 帧 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
