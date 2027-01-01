"""仿真全向 / 差速底盘：速度指令积分成里程计位姿。

- 加速度限制：每次积分时速度向指令值以 `max_accel` 逼近。
- 指令超时：超过 `command_timeout_s` 没有新指令自动停车（接口要求）。
"""

from __future__ import annotations

import math
from typing import Any

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import DeviceNotConnectedError, ValidationError
from emb_core.registry import BuildContext
from emb_core.types import BaseState, BaseVelocity, Pose2D


def _approach(current: float, target: float, max_delta: float) -> float:
    delta = target - current
    if abs(delta) <= max_delta:
        return target
    return current + math.copysign(max_delta, delta)


class SimBase:
    """仿真底盘。"""

    def __init__(
        self,
        name: str = "base",
        holonomic: bool = True,
        max_linear_m_s: float = 0.3,
        max_angular_rad_s: float = 1.0,
        max_linear_accel_m_s2: float = 0.5,
        max_angular_accel_rad_s2: float = 2.0,
        command_timeout_s: float = 0.5,
        clock: Clock | None = None,
    ) -> None:
        if command_timeout_s <= 0:
            raise ValidationError("command_timeout_s 必须为正")
        self.name = name
        self._holonomic = bool(holonomic)
        self._vmax = float(max_linear_m_s)
        self._wmax = float(max_angular_rad_s)
        self._amax = float(max_linear_accel_m_s2)
        self._alpha_max = float(max_angular_accel_rad_s2)
        self._timeout = float(command_timeout_s)
        self._clock = clock or MonotonicClock()
        self._pose = Pose2D(0.0, 0.0, 0.0)
        self._vel = BaseVelocity()
        self._cmd = BaseVelocity()
        self._cmd_s = -math.inf
        self._last_s: float | None = None
        self._connected = False

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> SimBase:
        return cls(clock=ctx.clock, **cfg)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if not self._connected:
            self._connected = True
            self._last_s = self._clock.now_s()

    def disconnect(self) -> None:
        self._connected = False

    def _require(self) -> None:
        if not self._connected:
            raise DeviceNotConnectedError(f"底盘 {self.name} 未连接")

    def _integrate(self) -> float:
        now = self._clock.now_s()
        last = self._last_s if self._last_s is not None else now
        dt = max(0.0, now - last)
        steps = max(1, math.ceil(dt / 0.01)) if dt > 0 else 0
        h = dt / steps if steps else 0.0
        for i in range(steps):
            t = last + (i + 1) * h
            target = self._cmd if t - self._cmd_s <= self._timeout else BaseVelocity()
            vx = _approach(self._vel.vx_m_s, target.vx_m_s, self._amax * h)
            vy = _approach(self._vel.vy_m_s, target.vy_m_s, self._amax * h)
            wz = _approach(self._vel.wz_rad_s, target.wz_rad_s, self._alpha_max * h)
            self._vel = BaseVelocity(vx, vy, wz, stamp_s=t)
            self._pose = self._pose.compose(Pose2D(vx * h, vy * h, wz * h))
        self._last_s = now
        return now

    def read_state(self) -> BaseState:
        self._require()
        now = self._integrate()
        return BaseState(pose=self._pose, velocity=self._vel, stamp_s=now)

    def send_velocity(self, cmd: BaseVelocity) -> None:
        self._require()
        now = self._integrate()
        vy = cmd.vy_m_s if self._holonomic else 0.0
        lin = math.hypot(cmd.vx_m_s, vy)
        scale = min(1.0, self._vmax / lin) if lin > 0 else 1.0
        wz = max(-self._wmax, min(self._wmax, cmd.wz_rad_s))
        self._cmd = BaseVelocity(cmd.vx_m_s * scale, vy * scale, wz, stamp_s=now)
        self._cmd_s = now

    def stop(self) -> None:
        self._require()
        self._integrate()
        self._cmd = BaseVelocity()
        self._vel = BaseVelocity(stamp_s=self._clock.now_s())
        self._cmd_s = self._clock.now_s()

    def reset_pose(self, pose: Pose2D | None = None) -> None:
        """重置里程计位姿（仿真辅助）。"""
        self._pose = pose or Pose2D(0.0, 0.0, 0.0)
