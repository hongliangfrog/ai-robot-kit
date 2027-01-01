"""全身协调（平台缺口 G5）：底盘 + 手臂的加权阻尼最小二乘速度控制，"边走边伸手"。

状态 q = [x_b, y_b, θ_b, q_arm...]（底盘在世界系，手臂关节），末端位置 p(q) = T_world_base(x, y, θ) · T_base_arm · FK(q_arm)。

    wb = WholeBody(chain, T_base_arm, lo, hi, WholeBodyConfig(base_weight=4.0))
    (vx, vy, wz), dq_arm = wb.step(base_pose, q_arm, p_target_world, dt)

- 加权 DLS：dq = W⁻¹Jᵀ(J W⁻¹ Jᵀ + λ²I)⁻¹ · (k · e)，W = diag(底盘权重, 手臂权重)；
  底盘权重大 → 优先用手臂（小范围修正），误差大 / 手臂快到边界时自然由底盘承担；
- 零空间：手臂关节居中（远离限位）；
- 底盘非全向（差速）：vy 对应列置零；
- 限速：底盘线速度 / 角速度、关节速度分别按比例缩放；
- 输出底盘速度在**机体系**（直接下发 `BaseVelocity`），手臂为关节增量（经安全链下发）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.kinematics import KinematicChain
from emb_core.types import VectorLike


@dataclass(frozen=True)
class WholeBodyConfig:
    base_weight: float = 4.0  # 越大越不愿意动底盘
    base_yaw_weight: float = 8.0
    arm_weight: float = 1.0
    damping: float = 0.05
    gain: float = 2.0
    holonomic: bool = True
    v_base_max: float = 0.2
    w_base_max: float = 0.6
    qd_max: float = 1.0
    null_gain: float = 0.3
    tol_m: float = 0.005


@dataclass
class WholeBody:
    chain: KinematicChain
    T_base_arm: np.ndarray  # 4×4：手臂基座在底盘系
    lo: np.ndarray
    hi: np.ndarray
    cfg: WholeBodyConfig = field(default_factory=WholeBodyConfig)

    def tcp_world(self, base: VectorLike, q_arm: VectorLike) -> np.ndarray:
        x, y, th = (float(v) for v in base)
        c, s = math.cos(th), math.sin(th)
        T_wb = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        p_arm = np.append(self.chain.tcp_position_m(np.asarray(q_arm, float)), 1.0)
        out: np.ndarray = (T_wb @ np.asarray(self.T_base_arm, float) @ p_arm)[:3]
        return out

    def jacobian(self, base: VectorLike, q_arm: VectorLike, eps: float = 1e-6) -> np.ndarray:
        """3 × (3 + n)：列 = [x_b, y_b, θ_b, q_arm...]（世界系）。"""
        b = np.asarray(base, float)
        q = np.asarray(q_arm, float)
        p0 = self.tcp_world(b, q)
        n = len(q)
        J = np.zeros((3, 3 + n))
        J[0, 0] = 1.0
        J[1, 1] = 1.0
        bb = b.copy()
        bb[2] += eps
        J[:, 2] = (self.tcp_world(bb, q) - p0) / eps
        for i in range(n):
            qq = q.copy()
            qq[i] += eps
            J[:, 3 + i] = (self.tcp_world(b, qq) - p0) / eps
        return J

    def step(
        self,
        base: Sequence[float],
        q_arm: Sequence[float],
        target_world: Sequence[float],
        dt: float,
    ) -> tuple[tuple[float, float, float], np.ndarray, float]:
        """返回 (底盘机体系速度, 关节增量, 当前误差 m)。"""
        c = self.cfg
        b = np.asarray(base, float)
        q = np.asarray(q_arm, float)
        e = np.asarray(target_world, float) - self.tcp_world(b, q)
        err = float(np.linalg.norm(e))
        n = len(q)
        if err < c.tol_m:
            return (0.0, 0.0, 0.0), np.zeros(n), err
        J = self.jacobian(b, q)
        w = np.array(
            [c.base_weight, c.base_weight if c.holonomic else 1e9, c.base_yaw_weight]
            + [c.arm_weight] * n
        )
        # 关节接近限位：增大该关节权重（越近越不愿意动）
        lo, hi = np.asarray(self.lo, float)[:n], np.asarray(self.hi, float)[:n]
        room = np.minimum(q - lo, hi - q) / np.maximum(hi - lo, 1e-6)
        w[3:] *= 1.0 + 4.0 * np.clip(0.1 - room, 0.0, 0.1) / 0.1
        Winv = np.diag(1.0 / w)
        A = J @ Winv @ J.T + c.damping**2 * np.eye(3)
        J_pinv = Winv @ J.T @ np.linalg.inv(A)
        dq = J_pinv @ (c.gain * e)
        # 零空间：手臂关节居中
        grad = np.zeros(3 + n)
        grad[3:] = -((q - (lo + hi) / 2) / np.maximum(hi - lo, 1e-6))
        N = np.eye(3 + n) - J_pinv @ J
        dq += c.null_gain * (N @ grad)
        if not c.holonomic:
            dq[1] = 0.0
        # 世界系底盘速度 → 机体系
        cs, sn = math.cos(b[2]), math.sin(b[2])
        vx = cs * dq[0] + sn * dq[1]
        vy = -sn * dq[0] + cs * dq[1]
        if not c.holonomic:
            vy = 0.0
        wz = dq[2]
        v = math.hypot(vx, vy)
        k = min(
            1.0,
            c.v_base_max / v if v > 1e-12 else 1.0,
            c.w_base_max / abs(wz) if abs(wz) > 1e-12 else 1.0,
        )
        qd = dq[3:]
        m = float(np.max(np.abs(qd))) if n else 0.0
        k = min(k, c.qd_max / m if m > 1e-12 else 1.0)  # 统一比例缩放：保持末端运动方向
        dq_arm = qd * k * dt
        # 限位投影
        dq_arm = np.clip(q + dq_arm, lo, hi) - q
        return (float(vx * k), float(vy * k), float(wz * k)), dq_arm, err
