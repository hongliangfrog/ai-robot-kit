"""Episode 的读写（ADR-0011）。

目录布局::

    <root>/<episode_id>/
    ├── meta.json
    ├── data.npz            timestamp_s (N,), state/<臂> (N, n), action (N, D), action_stamp_s (N,)
    └── images_<相机>.npz   color (N, H, W, 3) uint8, stamp_s (N,)

写入时先写 `<episode_id>.tmp/`，完成后原子重命名；中断不会留下半个 episode。
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.types import FloatArray, JointCommand, Observation
from emb_data.schema import EpisodeMeta


@dataclass
class Episode:
    """内存中的 episode。数组第一维都是帧。"""

    meta: EpisodeMeta
    timestamp_s: FloatArray
    states: dict[str, FloatArray]
    action: FloatArray
    action_stamp_s: FloatArray
    images: dict[str, np.ndarray] = field(default_factory=dict)
    image_stamps_s: dict[str, FloatArray] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.timestamp_s.shape[0])

    def validate(self) -> None:
        n = self.num_frames
        if self.meta.num_frames != n:
            raise ValidationError(f"meta.num_frames={self.meta.num_frames}，实际 {n} 帧")
        if self.action.ndim != 2 or self.action.shape[0] != n:
            raise ValidationError(f"action 形状应为 ({n}, D)，实际 {self.action.shape}")
        if self.meta.action_names and self.action.shape[1] != len(self.meta.action_names):
            raise ValidationError("action 维度与 meta.action_names 不一致")
        if self.action_stamp_s.shape != (n,):
            raise ValidationError("action_stamp_s 长度与帧数不一致")
        for key, arr in self.states.items():
            if arr.ndim != 2 or arr.shape[0] != n:
                raise ValidationError(f"state/{key} 形状应为 ({n}, n)，实际 {arr.shape}")
        for cam, imgs in self.images.items():
            if imgs.ndim != 4 or imgs.shape[0] != n or imgs.shape[3] != 3 or imgs.dtype != np.uint8:
                raise ValidationError(
                    f"images/{cam} 形状应为 ({n}, H, W, 3) uint8，实际 {imgs.shape} {imgs.dtype}"
                )
            if self.image_stamps_s.get(cam) is None or self.image_stamps_s[cam].shape != (n,):
                raise ValidationError(f"images/{cam} 缺少逐帧时间戳")


class EpisodeRecorder:
    """在控制循环中逐帧记录，结束时写盘。

    作为 `ControlLoop.run(record_hook=...)` 使用::

        rec = EpisodeRecorder(action_arms=("main",))
        loop.run(record_hook=rec.record)
        rec.save(root, meta)

    记录的动作是**经过安全链之后实际下发的指令**（遥操作采集时即示教动作）。
    """

    def __init__(
        self,
        action_arms: Sequence[str],
        cameras: Sequence[str] | None = None,
        max_frames: int = 36_000,
    ) -> None:
        if not action_arms:
            raise ValidationError("至少需要一个机械臂")
        self.action_arms = tuple(action_arms)
        self.cameras = None if cameras is None else tuple(cameras)
        self.max_frames = int(max_frames)
        self.clear()

    def clear(self) -> None:
        self._t: list[float] = []
        self._states: dict[str, list[FloatArray]] = {}
        self._actions: list[FloatArray] = []
        self._action_t: list[float] = []
        self._images: dict[str, list[np.ndarray]] = {}
        self._image_t: dict[str, list[float]] = {}

    @property
    def num_frames(self) -> int:
        return len(self._t)

    def record(self, obs: Observation, commands: Mapping[str, JointCommand]) -> None:
        if len(self._t) >= self.max_frames:
            raise ValidationError(f"episode 超过最大帧数 {self.max_frames}，请检查采集是否忘记结束")
        missing = [a for a in self.action_arms if a not in commands]
        if missing:
            raise ValidationError(f"缺少机械臂 {missing} 的指令")
        self._t.append(obs.stamp_s)
        for arm, js in obs.joints.items():
            self._states.setdefault(arm, []).append(np.asarray(js.position_rad))
        self._actions.append(
            np.concatenate([np.asarray(commands[a].position_rad) for a in self.action_arms])
        )
        self._action_t.append(max(commands[a].stamp_s for a in self.action_arms))
        cams = self.cameras if self.cameras is not None else tuple(obs.images)
        for cam in cams:
            if cam not in obs.images:
                raise ValidationError(f"观测缺少相机 {cam!r}")
            frame = obs.images[cam]
            self._images.setdefault(cam, []).append(np.asarray(frame.color))
            self._image_t.setdefault(cam, []).append(frame.stamp_s)

    def to_episode(self, meta: EpisodeMeta) -> Episode:
        if not self._t:
            raise ValidationError("没有记录任何帧")
        ep = Episode(
            meta=replace(
                meta, num_frames=len(self._t), cameras=tuple(self._images) or meta.cameras
            ),
            timestamp_s=np.asarray(self._t, dtype=np.float64),
            states={k: np.stack(v) for k, v in self._states.items()},
            action=np.stack(self._actions),
            action_stamp_s=np.asarray(self._action_t, dtype=np.float64),
            images={k: np.stack(v) for k, v in self._images.items()},
            image_stamps_s={k: np.asarray(v, dtype=np.float64) for k, v in self._image_t.items()},
        )
        ep.validate()
        return ep

    def save(self, root: str | Path, meta: EpisodeMeta) -> Path:
        return write_episode(root, self.to_episode(meta))


def write_episode(root: str | Path, episode: Episode, overwrite: bool = False) -> Path:
    """原子写入一个 episode，返回目录。"""
    episode.validate()
    root_p = Path(root)
    root_p.mkdir(parents=True, exist_ok=True)
    final = root_p / episode.meta.episode_id
    if final.exists() and not overwrite:
        raise ConfigError(f"episode 已存在：{final}")
    tmp = root_p / f"{episode.meta.episode_id}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    arrays: dict[str, Any] = {
        "timestamp_s": episode.timestamp_s,
        "action": episode.action,
        "action_stamp_s": episode.action_stamp_s,
    }
    for key, arr in episode.states.items():
        arrays[f"state/{key}"] = arr
    np.savez(tmp / "data.npz", **arrays)
    for cam, imgs in episode.images.items():
        np.savez_compressed(
            tmp / f"images_{cam}.npz", color=imgs, stamp_s=episode.image_stamps_s[cam]
        )
    episode.meta.save(tmp / "meta.json")
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    return final


def read_episode(path: str | Path, load_images: bool = True) -> Episode:
    p = Path(path)
    meta = EpisodeMeta.load(p / "meta.json")
    with np.load(p / "data.npz") as data:
        states = {
            k[len("state/") :]: np.asarray(data[k]) for k in data.files if k.startswith("state/")
        }
        ep = Episode(
            meta=meta,
            timestamp_s=np.asarray(data["timestamp_s"]),
            states=states,
            action=np.asarray(data["action"]),
            action_stamp_s=np.asarray(data["action_stamp_s"]),
        )
    if load_images:
        for cam in meta.cameras:
            f = p / f"images_{cam}.npz"
            if not f.is_file():
                raise ValidationError(f"缺少图像文件 {f}")
            with np.load(f) as img:
                ep.images[cam] = np.asarray(img["color"])
                ep.image_stamps_s[cam] = np.asarray(img["stamp_s"])
    return ep


def iter_episode_dirs(root: str | Path) -> Iterator[Path]:
    """按名称顺序列出 root 下的 episode 目录（跳过未完成的 .tmp）。"""
    root_p = Path(root)
    if not root_p.is_dir():
        raise ConfigError(f"数据目录不存在：{root_p}")
    for d in sorted(root_p.iterdir()):
        if d.is_dir() and not d.name.endswith(".tmp") and (d / "meta.json").is_file():
            yield d


def file_digest(path: str | Path, length: int = 12) -> str:
    """文件内容的短哈希，用于在元数据中记录标定文件版本。"""
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return h[:length]
