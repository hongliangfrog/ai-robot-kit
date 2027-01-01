"""安全过滤器。每个过滤器是纯函数：给定指令和当前状态，返回判定。

语义（C++ 运行时 `emb_runtime/safety.hpp` 与此逐条一致，由 tests/golden/safety.json 保证）：

| 过滤器 | 条件 | 结果 | 原因代码 |
|---|---|---|---|
| JointLimitFilter | 目标超出 [lower+margin, upper-margin] | 裁剪到范围内，CLAMPED | `joint_limit:<i>` |
| VelocityLimitFilter | 单周期位移 > max_rad_s * period_s | 限制到最大位移，CLAMPED | `velocity_limit:<i>` |
| WorkspaceFilter | 目标位形的 TCP 超出包围盒 | 保持，ESTOP | `workspace` |
| EffortGuard | 当前测量力矩绝对值 > 上限 | 保持，ESTOP | `effort:<i>` |
| EffortGuard（`require_effort`） | 设备没有返回力矩 | 保持，ESTOP | `effort_missing` |

`hold=True` 的指令（保持当前位置）不做修改，直接通过。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from emb_core.errors import ValidationError
from emb_core.interfaces import SafetyDecision, SafetyLevel
from emb_core.kinematics import KinematicChain
from emb_core.types import FloatArray, JointCommand, JointState, as_vector


def hold_command(state: JointState, stamp_s: float) -> JointCommand:
    """保持当前位置的指令。"""
    return JointCommand(position_rad=state.position_rad, stamp_s=stamp_s, hold=True)


def _check_dims(cmd: JointCommand, state: JointState, n: int, name: str) -> None:
    if cmd.num_joints != n or state.num_joints != n:
        raise ValidationError(
            f"{name}: 配置 {n} 个关节，指令 {cmd.num_joints}、状态 {state.num_joints}"
        )


def _replace_position(cmd: JointCommand, position: FloatArray) -> JointCommand:
    return JointCommand(
        position_rad=position, velocity_rad_s=cmd.velocity_rad_s, stamp_s=cmd.stamp_s, hold=cmd.hold
    )


class JointLimitFilter:
    """关节位置限位（带安全余量）。"""

    name = "joint_limit"

    def __init__(
        self, lower_rad: Sequence[float], upper_rad: Sequence[float], margin_rad: float = 0.0
    ) -> None:
        lower = as_vector(lower_rad, "lower_rad")
        upper = as_vector(upper_rad, "upper_rad", lower.shape[0])
        if margin_rad < 0:
            raise ValidationError(f"margin_rad 不能为负：{margin_rad}")
        lo = lower + margin_rad
        hi = upper - margin_rad
        if np.any(lo > hi):
            raise ValidationError(
                "限位加余量后下限大于上限，请检查 lower_rad / upper_rad / margin_rad"
            )
        self.lower_rad: FloatArray = lo
        self.upper_rad: FloatArray = hi
        self.num_joints = int(lower.shape[0])

    def filter(self, cmd: JointCommand, state: JointState) -> SafetyDecision:
        _check_dims(cmd, state, self.num_joints, self.name)
        if cmd.hold:
            return SafetyDecision(SafetyLevel.OK, cmd)
        q = np.asarray(cmd.position_rad)
        clipped = np.clip(q, self.lower_rad, self.upper_rad)
        idx = [int(i) for i in np.nonzero(clipped != q)[0]]
        if not idx:
            return SafetyDecision(SafetyLevel.OK, cmd)
        return SafetyDecision(
            SafetyLevel.CLAMPED,
            _replace_position(cmd, clipped),
            tuple(f"{self.name}:{i}" for i in idx),
        )


class VelocityLimitFilter:
    """单周期最大位移限制（等效关节速度上限）。"""

    name = "velocity_limit"

    def __init__(self, max_rad_s: Sequence[float], period_s: float) -> None:
        vmax = as_vector(max_rad_s, "max_rad_s")
        if np.any(vmax <= 0):
            raise ValidationError("max_rad_s 必须全部为正")
        if period_s <= 0:
            raise ValidationError(f"period_s 必须为正：{period_s}")
        self.max_step_rad: FloatArray = vmax * float(period_s)
        self.num_joints = int(vmax.shape[0])
        # 运行时降速倍率（灰度策略、人员接近）：只能收紧，(0, 1]；配置的上限永远不会被放宽
        self.runtime_scale = 1.0

    def set_runtime_scale(self, scale: float) -> None:
        s = float(scale)
        if not np.isfinite(s):
            raise ValidationError(f"降速倍率无效：{scale!r}")
        self.runtime_scale = min(1.0, max(1e-3, s))

    def filter(self, cmd: JointCommand, state: JointState) -> SafetyDecision:
        _check_dims(cmd, state, self.num_joints, self.name)
        if cmd.hold:
            return SafetyDecision(SafetyLevel.OK, cmd)
        q_now = np.asarray(state.position_rad)
        delta = np.asarray(cmd.position_rad) - q_now
        step = self.max_step_rad * self.runtime_scale
        limited = np.clip(delta, -step, step)
        idx = [int(i) for i in np.nonzero(limited != delta)[0]]
        if not idx:
            return SafetyDecision(SafetyLevel.OK, cmd)
        return SafetyDecision(
            SafetyLevel.CLAMPED,
            _replace_position(cmd, q_now + limited),
            tuple(f"{self.name}:{i}" for i in idx),
        )


class WorkspaceFilter:
    """TCP 工作空间包围盒（基座坐标系）。目标位形越界时拒绝并急停。"""

    name = "workspace"

    def __init__(
        self, chain: KinematicChain, min_xyz_m: Sequence[float], max_xyz_m: Sequence[float]
    ) -> None:
        lo = as_vector(min_xyz_m, "min_xyz_m", 3)
        hi = as_vector(max_xyz_m, "max_xyz_m", 3)
        if np.any(lo >= hi):
            raise ValidationError("工作空间 min_xyz_m 必须小于 max_xyz_m")
        self.chain = chain
        self.min_xyz_m: FloatArray = lo
        self.max_xyz_m: FloatArray = hi
        self.num_joints = chain.num_joints

    def filter(self, cmd: JointCommand, state: JointState) -> SafetyDecision:
        _check_dims(cmd, state, self.num_joints, self.name)
        if cmd.hold:
            return SafetyDecision(SafetyLevel.OK, cmd)
        p = self.chain.tcp_position_m(cmd.position_rad)
        if np.all(p >= self.min_xyz_m) and np.all(p <= self.max_xyz_m):
            return SafetyDecision(SafetyLevel.OK, cmd)
        return SafetyDecision(SafetyLevel.ESTOP, hold_command(state, cmd.stamp_s), (self.name,))


class EffortGuard:
    """测量力矩保护：防止夹手、撞桌时继续加力。

    `require_effort=True`（真机配置应开启）：设备没有返回力矩时判 ESTOP，
    避免"以为有力矩保护、其实没有数据"的静默失效。
    """

    name = "effort"

    def __init__(self, max_abs_nm: Sequence[float], require_effort: bool = False) -> None:
        limit = as_vector(max_abs_nm, "max_abs_nm")
        if np.any(limit <= 0):
            raise ValidationError("max_abs_nm 必须全部为正")
        self.max_abs_nm: FloatArray = limit
        self.num_joints = int(limit.shape[0])
        self.require_effort = bool(require_effort)

    def filter(self, cmd: JointCommand, state: JointState) -> SafetyDecision:
        _check_dims(cmd, state, self.num_joints, self.name)
        if state.effort_nm is None:
            if self.require_effort:
                return SafetyDecision(
                    SafetyLevel.ESTOP, hold_command(state, cmd.stamp_s), ("effort_missing",)
                )
            return SafetyDecision(SafetyLevel.OK, cmd)
        idx = [int(i) for i in np.nonzero(np.abs(state.effort_nm) > self.max_abs_nm)[0]]
        if not idx:
            return SafetyDecision(SafetyLevel.OK, cmd)
        return SafetyDecision(
            SafetyLevel.ESTOP,
            hold_command(state, cmd.stamp_s),
            tuple(f"{self.name}:{i}" for i in idx),
        )
