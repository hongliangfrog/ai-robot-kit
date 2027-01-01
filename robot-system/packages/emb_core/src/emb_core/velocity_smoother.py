"""底盘速度平滑器（控制导航待办 C1，Nav2 velocity_smoother 的做法）。

    vs = VelocitySmoother(SmootherConfig(max_accel=(0.5, 0.5, 1.5), max_decel=(-0.8, -0.8, -2.0)))
    vx, vy, wz = vs.step((vx_cmd, vy_cmd, wz_cmd), now)

- 分轴限幅：加速（|v| 增大）用 `max_accel`，减速（|v| 减小或反向）用 `max_decel`；
- 同比例缩放：任一轴被限幅时，其余轴按同一比例缩放（保持运动方向，避免弧线走形）；
- 速度上限 + 死区（绝对值小于死区的指令置零，防止电机低速抖动）；
- 指令超时：超过 `timeout_s` 没有新指令 → 目标归零（按减速度停下，而不是保持最后指令）；
- 急停类指令（全零且 `hard_stop=True`）直接归零，不做斜坡。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SmootherConfig:
    max_velocity: tuple[float, float, float] = (0.4, 0.3, 1.2)
    min_velocity: tuple[float, float, float] = (-0.2, -0.3, -1.2)
    max_accel: tuple[float, float, float] = (0.5, 0.5, 1.5)  # 正数
    max_decel: tuple[float, float, float] = (-0.8, -0.8, -2.0)  # 负数
    deadband: tuple[float, float, float] = (0.0, 0.0, 0.0)
    timeout_s: float = 0.5
    scale_velocities: bool = True
    # 精化 R4：open_loop（内部速度只由自己积分）/ closed_loop（以里程计速度为当前速度，Nav2 CLOSED_LOOP）
    feedback: str = "open_loop"
    feedback_tol: tuple[float, float, float] = (
        0.05,
        0.05,
        0.1,
    )  # 内部速度与测量相差超过它才以测量为准

    def validate(self) -> None:
        if self.feedback not in ("open_loop", "closed_loop"):
            raise ValueError("feedback 只能是 open_loop / closed_loop")
        for name in ("max_velocity", "min_velocity", "max_accel", "max_decel", "deadband"):
            if len(getattr(self, name)) != 3:
                raise ValueError(f"{name} 应为 3 维 (vx, vy, wz)")
        if any(a <= 0 for a in self.max_accel) or any(d >= 0 for d in self.max_decel):
            raise ValueError("max_accel 应为正、max_decel 应为负")
        if any(lo > hi for lo, hi in zip(self.min_velocity, self.max_velocity)):
            raise ValueError("min_velocity 不能大于 max_velocity")


@dataclass
class VelocitySmoother:
    config: SmootherConfig = field(default_factory=SmootherConfig)
    v: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    _t: float | None = None
    _cmd_t: float | None = None

    def __post_init__(self) -> None:
        self.config.validate()

    def reset(self, v: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        self.v, self._t, self._cmd_t = [float(x) for x in v], None, None

    def step(
        self,
        cmd: Sequence[float],
        now: float,
        hard_stop: bool = False,
        measured: Sequence[float] | None = None,
    ) -> tuple[float, float, float]:
        """`measured`：底盘实测速度（机体系）；闭环模式下用于纠正内部速度。"""
        c = self.config
        dt = 0.0 if self._t is None else max(0.0, now - self._t)
        self._t = now
        self._cmd_t = now
        if c.feedback == "closed_loop" and measured is not None:
            # 被推 / 打滑 / 被碰撞监控截断 / 急停恢复后：以实测为起点做斜坡，避免从"想象中的速度"跳变
            self.v = [
                float(m) if abs(float(m) - v) > tol else v
                for m, v, tol in zip(measured, self.v, c.feedback_tol)
            ]
        if hard_stop:
            self.v = [0.0, 0.0, 0.0]
            return 0.0, 0.0, 0.0
        target = [min(c.max_velocity[i], max(c.min_velocity[i], float(cmd[i]))) for i in range(3)]
        target = [0.0 if abs(t) < c.deadband[i] else t for i, t in enumerate(target)]
        return self._apply(target, dt)

    def tick(self, now: float) -> tuple[float, float, float]:
        """无新指令时周期调用：超时则按减速度归零。"""
        if self._t is None:
            return 0.0, 0.0, 0.0
        dt = max(0.0, now - self._t)
        self._t = now
        stale = self._cmd_t is None or now - self._cmd_t > self.config.timeout_s
        return self._apply([0.0, 0.0, 0.0] if stale else list(self.v), dt)

    def _apply(self, target: list[float], dt: float) -> tuple[float, float, float]:
        if dt <= 0:
            # 第一帧：没有时间基准，保持当前速度（从零开始的斜坡在下一帧起算）
            return self.v[0], self.v[1], self.v[2]
        desired = [t - v for t, v in zip(target, self.v)]
        ratio = 1.0
        clipped = []
        for i, d in enumerate(desired):
            lo, hi = self._accel_window(i, dt)
            cd = min(hi, max(lo, d))
            clipped.append(cd)
            if abs(d) > 1e-12 and abs(cd) < abs(d):
                ratio = min(ratio, abs(cd) / abs(d))
        if self.config.scale_velocities and ratio < 1.0:
            # 同比例：所有轴按最受限的一轴缩放（保持方向）；缩放后仍不超各自区间
            out = []
            for i, d in enumerate(desired):
                lo, hi = self._accel_window(i, dt)
                out.append(min(hi, max(lo, d * ratio)))
            clipped = out
        self.v = [v + d for v, d in zip(self.v, clipped)]
        self.v = [0.0 if abs(x) < 1e-9 else x for x in self.v]
        return self.v[0], self.v[1], self.v[2]

    def _accel_window(self, i: int, dt: float) -> tuple[float, float]:
        c, cur = self.config, self.v[i]
        acc, dec = c.max_accel[i] * dt, -c.max_decel[i] * dt
        if cur > 0:
            return -dec, acc  # 向下 = 减速，向上 = 加速
        if cur < 0:
            return -acc, dec  # 向下 = 加速（更负），向上 = 减速
        return -acc, acc


def max_stop_distance(v: float, decel: float) -> float:
    """以减速度 decel（负数）从 v 停下的距离。"""
    return v * v / (2 * abs(decel)) if decel else math.inf
