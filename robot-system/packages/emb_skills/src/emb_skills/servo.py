"""笛卡尔伺服（控制导航待办 C8，MoveIt Servo 的做法）：末端速度指令 → 关节增量，实时遥操作 / 视觉伺服用。

    sv = CartesianServo(chain, lo, hi, ServoConfig())
    q_next, status = sv.step(q, twist=(vx, vy, vz[, wx, wy, wz]), dt=1/30)

- 速度映射：阻尼最小二乘 dq = Jᵀ(JJᵀ + λ²I)⁻¹ ẋ（`emb_core.ik_dls.jacobian`）；
- 奇异处理：条件数 > `lower_singularity` 时线性降速，> `hard_stop_singularity` 时停止（status = "singular"）；
  只在"朝奇异方向运动"时降速（沿最小奇异向量方向的分量与指令同号），离开奇异的指令不受限；
- 关节限位：离限位 < `joint_margin` 且朝限位运动的关节速度线性衰减到零（status = "joint_limit"）；
- 关节速度上限：超限时整体等比例缩放（保持末端方向）；
- 指令超时（`timeout_s`）内没有新指令 → 零速（status = "timeout"），由调用方用 `step(q, None, dt)` 驱动。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.ik_dls import jacobian
from emb_core.kinematics import KinematicChain


@dataclass(frozen=True)
class ServoConfig:
    position_only: bool = True
    damping: float = 0.02
    max_joint_vel: float = 1.0
    lower_singularity: float = 30.0
    hard_stop_singularity: float = 90.0
    joint_margin: float = 0.1
    timeout_s: float = 0.3
    max_linear: float = 0.15
    max_angular: float = 0.8


@dataclass
class CartesianServo:
    chain: KinematicChain
    lo: np.ndarray
    hi: np.ndarray
    cfg: ServoConfig = field(default_factory=ServoConfig)
    status: str = "ok"
    _t_cmd: float = -1e9
    _twist: np.ndarray | None = None

    def command(self, twist: Sequence[float], now: float) -> None:
        self._twist = np.asarray(twist, float)
        self._t_cmd = now

    def active_twist(self, now: float) -> np.ndarray | None:
        if self._twist is None or now - self._t_cmd > self.cfg.timeout_s:
            return None
        return self._twist

    def step(
        self, q: Sequence[float], twist: Sequence[float] | None, dt: float
    ) -> tuple[np.ndarray, str]:
        c = self.cfg
        n = self.chain.num_joints
        qv = np.asarray(q, float)[:n].copy()
        if twist is None:
            self.status = "timeout"
            return qv, self.status
        x = np.asarray(twist, float)
        dim = 3 if c.position_only else 6
        x = x[:dim] if len(x) >= dim else np.concatenate([x, np.zeros(dim - len(x))])
        # 指令限幅
        lin = np.linalg.norm(x[:3])
        if lin > c.max_linear:
            x[:3] *= c.max_linear / lin
        if dim == 6:
            ang = np.linalg.norm(x[3:])
            if ang > c.max_angular:
                x[3:] *= c.max_angular / ang
        J = jacobian(self.chain, qv, c.position_only)
        U, S, _Vt = np.linalg.svd(J, full_matrices=False)
        # 结构性不可达的方向（奇异值恒为 0，例如平面臂的 z）：从指令里去掉，条件数只看可达子空间
        rank = int(np.sum(1e-9 * max(float(S[0]), 1e-12) < S))
        if rank < dim:
            Ur = U[:, :rank]
            x = Ur @ (Ur.T @ x)
            S = S[:rank]
            U = Ur
        if rank == 0 or float(np.linalg.norm(x)) < 1e-12:
            self.status = "unreachable_direction" if rank < dim else "ok"
            return qv, self.status
        cond = float(S[0] / S[-1])
        scale = 1.0
        self.status = "ok"
        # 朝奇异方向？（最小奇异方向上的指令分量，且下一步条件数变大）
        toward = float(U[:, -1] @ x)
        dq_probe = J.T @ np.linalg.solve(J @ J.T + c.damping**2 * np.eye(dim), x)
        cond_next = np.inf
        try:
            Jn = jacobian(self.chain, qv + dq_probe * dt, c.position_only)
            Sn = np.linalg.svd(Jn, compute_uv=False)[:rank]
            cond_next = float(Sn[0] / Sn[-1]) if Sn[-1] > 1e-12 else np.inf
        except Exception:
            pass
        if cond_next > cond and abs(toward) > 1e-9:
            if cond >= c.hard_stop_singularity:
                self.status = "singular"
                return qv, self.status
            if cond > c.lower_singularity:
                scale = 1.0 - (cond - c.lower_singularity) / (
                    c.hard_stop_singularity - c.lower_singularity
                )
                self.status = "near_singular"
        dq = dq_probe * scale
        # 关节限位减速
        lo, hi = np.asarray(self.lo, float)[:n], np.asarray(self.hi, float)[:n]
        for i in range(n):
            room = (hi[i] - qv[i]) if dq[i] > 0 else (qv[i] - lo[i])
            if room < c.joint_margin:
                dq[i] *= max(0.0, room / c.joint_margin)
                self.status = "joint_limit"
        # 关节速度上限（等比例）
        vmax = float(np.max(np.abs(dq))) if dq.size else 0.0
        if vmax > c.max_joint_vel:
            dq *= c.max_joint_vel / vmax
        q_next = np.clip(qv + dq * dt, lo, hi)
        return q_next, self.status
