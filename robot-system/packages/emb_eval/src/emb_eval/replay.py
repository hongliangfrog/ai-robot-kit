"""回放测试（方案 8.0.8）：用录制的 episode 重新喂给策略，比较策略输出与录制动作。

用途：
- 真机失败复现：把失败 episode 的观测逐帧喂给策略，定位是哪一帧开始偏离；
- 回归：策略代码 / 前后处理改动后，同一段录制的输出不应变化（阈值内）；
- 部署一致性：Python 策略与 `RuntimePolicy`（C++）在同一段录制上的输出差异。

开环回放：不驱动机器人，只比较动作。观测里的图像来自录制（`load_images=True`）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.errors import ValidationError
from emb_core.interfaces import Policy
from emb_core.types import CameraFrame, FloatArray, JointState, Observation
from emb_data.episode import Episode
from emb_policies.executor import ChunkExecutor


@dataclass
class ReplayResult:
    episode_id: str
    frames: int
    errors_rad: FloatArray  # (N,) 每帧最大关节误差
    predicted: FloatArray  # (N, D)
    recorded: FloatArray  # (N, D)
    first_divergence: int | None = None
    stats: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "frames": self.frames,
            "first_divergence": self.first_divergence,
            **self.stats,
        }


def episode_observations(
    ep: Episode, joint_names: dict[str, Sequence[str]], features: dict[str, Any] | None = None
) -> list[Observation]:
    """把 episode 还原为逐帧观测。`joint_names`：每个机械臂的关节名（录制中只存了数组）。"""
    obs = []
    for i in range(ep.num_frames):
        t = float(ep.timestamp_s[i])
        joints = {
            arm: JointState(
                names=tuple(joint_names[arm]), position_rad=ep.states[arm][i], stamp_s=t
            )
            for arm in ep.states
        }
        images = {
            cam: CameraFrame(color=imgs[i], stamp_s=float(ep.image_stamps_s[cam][i]), frame_id=cam)
            for cam, imgs in ep.images.items()
        }
        obs.append(
            Observation(stamp_s=t, joints=joints, images=images, features=dict(features or {}))
        )
    return obs


def replay(
    policy: Policy,
    ep: Episode,
    joint_names: dict[str, Sequence[str]],
    policy_period_s: float,
    executor_mode: str = "latest",
    divergence_rad: float = 0.1,
    features: dict[str, Any] | None = None,
) -> ReplayResult:
    """开环回放：按 `policy_period_s` 调用策略，执行器在每帧给出目标，与录制动作比较。"""
    names = tuple(policy.spec.action_names)
    if ep.meta.action_names and tuple(ep.meta.action_names) != names:
        raise ValidationError(f"策略动作 {names} 与录制动作 {ep.meta.action_names} 不一致")
    observations = episode_observations(ep, joint_names, features)
    executor = ChunkExecutor(executor_mode)
    policy.reset()
    next_s = -np.inf
    predicted = np.zeros_like(ep.action)
    for i, obs in enumerate(observations):
        if obs.stamp_s >= next_s or not executor.has_action:
            executor.push(policy.act(obs))
            next_s = obs.stamp_s + policy_period_s
        predicted[i] = executor.action_at(obs.stamp_s)
    err = np.max(np.abs(predicted - ep.action), axis=1)
    over = np.nonzero(err > divergence_rad)[0]
    return ReplayResult(
        episode_id=ep.meta.episode_id,
        frames=ep.num_frames,
        errors_rad=err,
        predicted=predicted,
        recorded=np.asarray(ep.action),
        first_divergence=int(over[0]) if over.size else None,
        stats={
            "mean_error_rad": float(err.mean()),
            "p95_error_rad": float(np.percentile(err, 95)),
            "max_error_rad": float(err.max()),
            "diverged_fraction": float(over.size / max(1, err.size)),
        },
    )
