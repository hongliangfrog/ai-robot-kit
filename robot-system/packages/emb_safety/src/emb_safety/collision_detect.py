"""手臂碰撞检测（产品待办 P1）：接触发生后立刻停下，而不是等力矩超过绝对上限。

`EffortGuard` 只看力矩绝对值：上限设低了正常搬东西会误停，设高了撞到人要很大的力才停。
顶级产品用**残差**：实测力矩与"平时这个动作该有的力矩"的差值突变。位置环舵机没有动力学模型，
这里用两种不依赖模型、真机可用的信号：

1. **力矩残差**：每个关节维护力矩的慢速基线（指数滑动平均，时间常数 `baseline_tau_s`），
   |实测 − 基线| 超过 `effort_jump_nm` → 碰撞；基线只在"没有碰撞"时更新（碰撞后不会被慢慢吸收）；
2. **跟踪误差突变**：|指令位置 − 实测位置| 超过 `track_err_rad` 且比上一周期增长 > `track_jump_rad`
   → 被挡住了（没有力矩数据的舵机也能用）。

判定为碰撞 → `ESTOP`（锁存，保持当前位置）。实现 `SafetyFilter` 协议，放在安全链末尾。
抓取闭合时夹爪关节本来就会顶住物体：`ignore_joints` 排除夹爪。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from emb_core.errors import ValidationError
from emb_core.interfaces import SafetyDecision, SafetyLevel
from emb_core.types import FloatArray, JointCommand, JointState
from emb_safety.filters import hold_command


class CollisionDetector:
    name = "collision"

    def __init__(
        self,
        effort_jump_nm: Sequence[float],
        period_s: float,
        track_err_rad: float = 0.25,
        track_jump_rad: float = 0.05,
        baseline_tau_s: float = 0.5,
        ignore_joints: Sequence[int] = (),
        warmup_steps: int = 10,
    ) -> None:
        jump = np.asarray(effort_jump_nm, dtype=np.float64)
        if jump.ndim != 1 or np.any(jump <= 0):
            raise ValidationError("effort_jump_nm 必须全部为正")
        if period_s <= 0:
            raise ValidationError("period_s 必须为正")
        self.jump: FloatArray = jump
        self.num_joints = int(jump.shape[0])
        self.alpha = float(min(1.0, period_s / max(baseline_tau_s, 1e-6)))
        self.track_err = float(track_err_rad)
        self.track_jump = float(track_jump_rad)
        self.mask = np.ones(self.num_joints, dtype=bool)
        for i in ignore_joints:
            self.mask[int(i)] = False
        self.warmup = int(warmup_steps)
        self._baseline: FloatArray | None = None
        self._last_err: FloatArray | None = None
        self._steps = 0
        self.last_residual: FloatArray = np.zeros(self.num_joints)

    def reset(self) -> None:
        self._baseline = None
        self._last_err = None
        self._steps = 0

    def filter(self, cmd: JointCommand, state: JointState) -> SafetyDecision:
        if len(cmd.position_rad) != self.num_joints:
            raise ValidationError(
                f"{self.name}: 关节数 {len(cmd.position_rad)} ≠ {self.num_joints}"
            )
        self._steps += 1
        reasons: list[str] = []
        if state.effort_nm is not None:
            e = np.asarray(state.effort_nm, dtype=np.float64)
            if self._baseline is None:
                self._baseline = e.copy()
            res = np.abs(e - self._baseline)
            self.last_residual = res
            hit = (res > self.jump) & self.mask
            if self._steps > self.warmup and hit.any():
                reasons += [f"{self.name}:effort:{int(i)}" for i in np.nonzero(hit)[0]]
            else:
                self._baseline = self._baseline + self.alpha * (e - self._baseline)
        if not cmd.hold:
            err = np.abs(
                np.asarray(cmd.position_rad, float) - np.asarray(state.position_rad, float)
            )
            if self._last_err is not None and self._steps > self.warmup:
                grow = err - self._last_err
                hit = (err > self.track_err) & (grow > self.track_jump) & self.mask
                reasons += [f"{self.name}:track:{int(i)}" for i in np.nonzero(hit)[0]]
            self._last_err = err
        if reasons:
            return SafetyDecision(
                SafetyLevel.ESTOP, hold_command(state, cmd.stamp_s), tuple(reasons)
            )
        return SafetyDecision(SafetyLevel.OK, cmd)
