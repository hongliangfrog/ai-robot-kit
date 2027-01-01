#!/usr/bin/env python3
"""lerobot 训练入口的薄垫片：打一个数据读取的性能补丁后，原样调用 `lerobot.scripts.lerobot_train.main()`（ADR-0028）。

问题（lerobot 0.6.1 + datasets 4.8，2026-10-29 实测）：ACT 每个样本要取未来 100 步动作，
`DatasetReader._query_hf_dataset` 用 `hf_dataset[key][indices]` 取列；datasets 4.x 的列对象按行取再挑列，
图像存在 parquet 里时每个样本会顺带解码 2 路 × 101 帧 PNG：单样本约 700 ms，训练每步 1 s 以上花在读数据上。

补丁：每个键缓存一个只含该列的视图（`select_columns`），取到的数值完全相同，单样本降到约 30 ms。
只在本进程（及其 DataLoader worker）生效，不改 lerobot 安装目录。由 tools/train_lerobot.py 调用，参数与 `lerobot-train` 相同。

补丁依赖 lerobot 的私有 API：只在 `TESTED_LEROBOT` 列出的版本上打，其他版本直接报错
（`EMB_LEROBOT_SHIM_FORCE=1` 强制打）。升级 lerobot 前先跑 tests/tools/test_tools_lerobot_shim.py。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# HuggingFace 缓存（datasets 会把 parquet 转成 arrow 缓存，几 GB）跟数据放在一起（$EMB_DATA_DIR/hf_cache），
# 不落到 ~/.cache：2026-10-30 一次写了 2.2 GB 到系统盘，导致别的仓库的磁盘预检失败
os.environ.setdefault(
    "HF_HOME", str(Path(os.environ.get("EMB_DATA_DIR", str(Path.home() / "emb_data"))) / "hf_cache")
)

TESTED_LEROBOT = ("0.6.1",)


def check_version(version: str, force: bool = False) -> None:
    """lerobot 版本不在已测列表里时报错（补丁替换的是私有方法，签名可能已经变了）。"""
    if version in TESTED_LEROBOT or force:
        return
    raise RuntimeError(
        f"lerobot {version} 不在 lerobot_train_shim 测过的版本 {TESTED_LEROBOT} 里：先跑 "
        "tests/tools/test_tools_lerobot_shim.py 确认补丁前后取值一致，再把版本加进 TESTED_LEROBOT；"
        "临时绕过：EMB_LEROBOT_SHIM_FORCE=1"
    )


def patched_query_hf_dataset(self: Any, query_indices: dict[str, list[int]]) -> dict[str, Any]:
    """与 `DatasetReader._query_hf_dataset` 等价，按列缓存视图后取值。"""
    import torch

    cache = self.__dict__.setdefault("_emb_column_cache", {})
    out: dict[str, Any] = {}
    for key, q_idx in query_indices.items():
        if key in self._meta.video_keys:
            continue
        rel = (
            q_idx
            if self._absolute_to_relative_idx is None
            else [self._absolute_to_relative_idx[i] for i in q_idx]
        )
        if key not in cache:
            cache[key] = self.hf_dataset.select_columns([key])
        out[key] = torch.stack(cache[key][rel][key])
    return out


def apply_patch() -> None:
    from importlib.metadata import version

    from lerobot.datasets import dataset_reader as dr

    check_version(version("lerobot"), os.environ.get("EMB_LEROBOT_SHIM_FORCE") == "1")
    dr.DatasetReader._query_hf_dataset = patched_query_hf_dataset


def main() -> None:
    from lerobot.scripts.lerobot_train import main as lerobot_main

    sys.argv[0] = "lerobot-train"
    lerobot_main()


# 作为脚本运行时，导入阶段就打补丁：lerobot 的 DataLoader 默认用 spawn 启动 worker，worker 会把本脚本当作
# __mp_main__ 重新导入（不执行 main()），只有放在模块顶层，worker 里的 DatasetReader 才是打过补丁的版本。
# 被测试或其他代码 import 时不打（避免改动调用方进程里的 lerobot）。
if __name__ in ("__main__", "__mp_main__"):
    apply_patch()

if __name__ == "__main__":
    main()
