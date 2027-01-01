"""仿真机械臂：每个关节是一阶位置跟踪 + 速度上限的运动学模型。

模型（每个关节独立）：
    v = clip((q_target - q) / tau, -v_max, v_max)
    q += v * dt

时间由注入的时钟决定。仿真中使用 `SimClock`，读写时按经过的时间积分，结果完全确定。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import DeviceNotConnectedError, ValidationError
from emb_core.registry import BuildContext
from emb_core.types import FloatArray, JointCommand, JointState, as_vector


class SimArm:
    """一阶跟踪模型的仿真机械臂。"""

    def __init__(
        self,
        name: str = "main",
        num_joints: int | None = None,
        joint_names: Sequence[str] | None = None,
        initial_position_rad: Sequence[float] | None = None,
        lower_rad: Sequence[float] | None = None,
        upper_rad: Sequence[float] | None = None,
        max_velocity_rad_s: float | Sequence[float] = 2.0,
        time_constant_s: float = 0.05,
        effort_per_rad_nm: float = 0.0,
        clock: Clock | None = None,
    ) -> None:
        if joint_names is None:
            if num_joints is None:
                raise ValidationError("需要 num_joints 或 joint_names")
            joint_names = [f"j{i + 1}" for i in range(int(num_joints))]
        self.name = name
        self._names = tuple(str(n) for n in joint_names)
        n = len(self._names)
        if n == 0:
            raise ValidationError("机械臂至少需要一个关节")
        if time_constant_s <= 0:
            raise ValidationError(f"time_constant_s 必须为正：{time_constant_s}")
        self._q = np.array(
            as_vector(initial_position_rad or np.zeros(n), "initial_position_rad", n)
        )
        self._v = np.zeros(n)
        self._target = self._q.copy()
        self._lower = (
            as_vector(lower_rad, "lower_rad", n) if lower_rad is not None else np.full(n, -math.pi)
        )
        self._upper = (
            as_vector(upper_rad, "upper_rad", n) if upper_rad is not None else np.full(n, math.pi)
        )
        vmax = np.broadcast_to(np.asarray(max_velocity_rad_s, dtype=np.float64), (n,))
        self._vmax = np.array(vmax)
        self._tau = float(time_constant_s)
        self._k_effort = float(effort_per_rad_nm)
        self._clock = clock or MonotonicClock()
        self._last_s: float | None = None
        self._connected = False
        self.commands_received = 0

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> SimArm:
        return cls(clock=ctx.clock, **cfg)

    # ---------------------------------------------------------------- 生命周期

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._names

    def connect(self) -> None:
        if not self._connected:
            self._connected = True
            self._last_s = self._clock.now_s()

    def disconnect(self) -> None:
        self._connected = False

    # ---------------------------------------------------------------- 读写

    def _require(self) -> None:
        if not self._connected:
            raise DeviceNotConnectedError(f"机械臂 {self.name} 未连接")

    def _integrate(self) -> float:
        now = self._clock.now_s()
        last = self._last_s if self._last_s is not None else now
        dt = max(0.0, now - last)
        if dt > 0:
            # 按小步积分，避免大步长下的一阶模型越过目标
            steps = max(1, math.ceil(dt / (self._tau / 4.0)))
            h = dt / steps
            for _ in range(steps):
                v = np.clip((self._target - self._q) / self._tau, -self._vmax, self._vmax)
                self._q = np.clip(self._q + v * h, self._lower, self._upper)
                self._v = v
        self._last_s = now
        return now

    def read_state(self) -> JointState:
        self._require()
        now = self._integrate()
        effort = self._k_effort * (self._target - self._q) if self._k_effort else None
        return JointState(
            names=self._names,
            position_rad=self._q,
            velocity_rad_s=self._v,
            effort_nm=effort,
            stamp_s=now,
        )

    def send_command(self, cmd: JointCommand) -> None:
        self._require()
        if cmd.num_joints != len(self._names):
            raise ValidationError(
                f"机械臂 {self.name} 有 {len(self._names)} 个关节，指令维度为 {cmd.num_joints}"
            )
        self._integrate()
        target: FloatArray = self._q.copy() if cmd.hold else np.asarray(cmd.position_rad)
        # 设备层最后一道硬限位
        self._target = np.clip(target, self._lower, self._upper)
        self.commands_received += 1

    # ---------------------------------------------------------------- 仿真辅助

    def set_position(self, q_rad: Sequence[float]) -> None:
        """直接设置关节位置（episode 复位用）。"""
        q = np.asarray(as_vector(q_rad, "q_rad", len(self._names)))
        self._q = np.clip(q, self._lower, self._upper)
        self._target = self._q.copy()
        self._v = np.zeros_like(self._q)
        self._last_s = self._clock.now_s()
