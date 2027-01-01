"""导出为 LeRobotDataset（ADR-0010）。

已在 lerobot 0.6.1 上验证（2026-10-30）：数据集 v3 格式，写完要 `finalize()`；入口 `tools/export_lerobot.py`。

映射：
- `observation.state`：`state_keys` 中各臂关节位置拼接（按 `degrees` 换算为度，与 LeRobot SO-101 一致）；
- `action`：动作向量（同样换算）；
- `observation.images.<相机>`：图像（`use_videos=True` 时由 LeRobot 编码成视频，否则按 PNG 存进 parquet）；
- `task`：`meta.task`。
torch / lerobot 只在本模块导入（tools/layers.yaml）。
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.errors import ConfigError
from emb_data.episode import Episode

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError as exc:
    raise ImportError("需要安装 LeRobot：uv sync --extra lerobot") from exc


def build_features(
    ep: Episode,
    state_keys: Sequence[str],
    names: Sequence[str] | None = None,
    use_videos: bool = True,
) -> dict[str, Any]:
    state_dim = sum(ep.states[k].shape[1] for k in state_keys)
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": None},
        "action": {
            "dtype": "float32",
            "shape": (ep.action.shape[1],),
            "names": list(names or ep.meta.action_names) or None,
        },
    }
    for cam, imgs in ep.images.items():
        _, h, w, c = imgs.shape
        features[f"observation.images.{cam}"] = {
            "dtype": "video" if use_videos else "image",
            "shape": (h, w, c),
            "names": ["height", "width", "channels"],
        }
    return features


def export_episodes(
    episodes: Iterable[Episode],
    repo_id: str,
    root: str | Path,
    state_keys: Sequence[str] | None = None,
    degrees: bool = True,
    image_writer_threads: int = 2,
    use_videos: bool = True,
    image_writer_processes: int = 4,
) -> Any:
    """把 episode 写成一个本地 LeRobotDataset，返回数据集对象（上传 HF Hub 由调用方决定）。

    episode 逐条读取、逐条写入（内存只占一条）；`image_writer_threads`：LeRobot 异步写帧图像的线程数
    （0 = 同步写，几百条时慢一个数量级）；`image_writer_processes`：PNG 编码受 GIL 限制，多进程更快。`use_videos=False`：图像按 PNG 存进 parquet，不做视频编码
    （导出快、训练时解码也快，代价是占盘大几倍）。"""
    it = iter(episodes)
    first = next(it, None)
    if first is None:
        raise ConfigError("没有可导出的 episode")
    # 未指定时用录制元数据里的状态键（桌面单臂 main、轮式单臂 arm、双臂 left / right）
    state_keys = tuple(state_keys) if state_keys else tuple(first.meta.state_keys)
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=round(first.meta.fps),
        root=Path(root),
        robot_type=first.meta.robot,
        features=build_features(first, state_keys, use_videos=use_videos),
        use_videos=use_videos and bool(first.images),
        image_writer_threads=image_writer_threads if first.images else 0,
        image_writer_processes=image_writer_processes if first.images else 0,
    )
    conv = np.rad2deg if degrees else (lambda x: x)
    for ep in itertools.chain(
        (first,), it
    ):  # 不能写 (first, *it)：会把全部 episode（含图像）一次读进内存
        state = np.concatenate([ep.states[k] for k in state_keys], axis=1)
        for i in range(ep.num_frames):
            frame: dict[str, Any] = {
                "observation.state": conv(state[i]).astype(np.float32),
                "action": conv(ep.action[i]).astype(np.float32),
                "task": ep.meta.task,
            }
            for cam, imgs in ep.images.items():
                frame[f"observation.images.{cam}"] = imgs[i]
            dataset.add_frame(frame)
        dataset.save_episode()
    # LeRobotDataset v3（lerobot >= 0.4）：写完必须 finalize，否则最后一批 parquet / 元数据不落盘
    finalize = getattr(dataset, "finalize", None)
    if callable(finalize):
        finalize()
    return dataset
