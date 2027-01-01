"""定位器适配器（`Localizer` 接口）。

- `TrajectoryLocalizer`：回放 TUM 轨迹（离线评测、回放测试、没有 SLAM 后端时联调）。
- `OdometryLocalizer`：把底盘里程计（仿真中即真值）包装成定位器。

RTAB-Map / ORB-SLAM3 等真实后端以独立进程运行（Docker），适配器在容器就绪后实现，
接口与这里一致（ADR-0014）。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import ConfigError
from emb_core.interfaces import Base, PoseEstimate, TrackingState
from emb_core.registry import BuildContext
from emb_mapping.trajectory import Trajectory, read_tum


def pose2d_to_matrix(x_m: float, y_m: float, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[0, 3], T[1, 3] = x_m, y_m
    return T


class TrajectoryLocalizer:
    """按时钟回放轨迹。`latest()` 返回不晚于当前时刻的最后一个位姿。

    `gap_lost_s`：相邻两个位姿间隔超过该值的区间视为跟踪丢失（模拟 SLAM 丢失）。
    """

    def __init__(
        self,
        trajectory: Trajectory,
        clock: Clock | None = None,
        start_offset_s: float = 0.0,
        gap_lost_s: float = 0.5,
    ) -> None:
        if len(trajectory) == 0:
            raise ConfigError("轨迹为空")
        self._traj = trajectory
        self._clock = clock or MonotonicClock()
        self._t0 = self._clock.now_s() - float(start_offset_s)
        self._gap = float(gap_lost_s)
        self.relocalize_requests = 0

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> TrajectoryLocalizer:
        params = dict(cfg)
        path = Path(ctx.resolve_path(params.pop("path")))
        return cls(read_tum(path), clock=ctx.clock, **params)

    def latest(self) -> PoseEstimate | None:
        t = self._traj.stamps_s[0] + (self._clock.now_s() - self._t0)
        i = int(np.searchsorted(self._traj.stamps_s, t, side="right")) - 1
        if i < 0:
            return None
        stamp = float(self._traj.stamps_s[i])
        state = TrackingState.TRACKING
        if t - stamp > self._gap:
            state = TrackingState.LOST
        return PoseEstimate(stamp_s=stamp, T_map_body=self._traj.poses[i].copy(), state=state)

    def relocalize(self) -> bool:
        self.relocalize_requests += 1
        return True


class OdometryLocalizer:
    """底盘里程计 → 定位结果（`T_map_odom` 可设置，默认单位阵）。"""

    def __init__(
        self, base: Base, T_map_odom: np.ndarray | None = None, is_ground_truth: bool = False
    ) -> None:
        self._base = base
        self._T_map_odom = (
            np.eye(4) if T_map_odom is None else np.asarray(T_map_odom, dtype=np.float64)
        )
        self.is_ground_truth = bool(is_ground_truth)

    def latest(self) -> PoseEstimate | None:
        if not self._base.is_connected:
            return None
        st = self._base.read_state()
        T = self._T_map_odom @ pose2d_to_matrix(st.pose.x_m, st.pose.y_m, st.pose.yaw_rad)
        return PoseEstimate(stamp_s=st.stamp_s, T_map_body=T, state=TrackingState.TRACKING)

    def relocalize(self) -> bool:
        return False

    def set_map_from_odom(self, T_map_odom: np.ndarray) -> None:
        self._T_map_odom = np.asarray(T_map_odom, dtype=np.float64)


class CallbackLocalizer:
    """由回调提供位姿（桥接外部 SLAM 进程时使用：订阅线程更新，控制线程读取）。"""

    def __init__(
        self, fetch: Callable[[], PoseEstimate | None], relocalize: Callable[[], bool] | None = None
    ) -> None:
        self._fetch = fetch
        self._relocalize = relocalize

    def latest(self) -> PoseEstimate | None:
        return self._fetch()

    def relocalize(self) -> bool:
        return bool(self._relocalize()) if self._relocalize is not None else False
