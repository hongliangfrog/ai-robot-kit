"""数值逆运动学增强（产业级清单 1.6）：阻尼最小二乘（DLS）+ 零空间优化 + 关节限位回避 + 随机重启 + 可操作度。

    sol = solve(chain, target, q_seed, lo, hi, IkOptions(position_only=False))

- 雅可比：数值差分（与链定义解耦，任何 `KinematicChain` 可用）；6 维（位置 + 旋转轴角误差）或 3 维；
- 步长：自适应阻尼 λ² = λ₀² · (1 − (w / w₀)²)（w 为可操作度，靠近奇异时增大阻尼，Nakamura 1986）；
- 零空间：`(I − J⁺J)·∇h`，h = 关节居中（远离限位）或给定参考姿态；
- 限位：每步投影回 [lo, hi]；
- 多解：失败时从随机初值重启（最多 `restarts` 次），返回误差最小的解；`solve_all` 返回去重后的多组解。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.geometry import Transform
from emb_core.kinematics import KinematicChain
from emb_core.types import VectorLike


@dataclass(frozen=True)
class IkOptions:
    position_only: bool = True
    max_iterations: int = 200
    tol_pos_m: float = 1e-4
    tol_rot_rad: float = 1e-3
    lambda0: float = 0.05
    w0: float = 0.01  # 可操作度阈值（低于它开始加阻尼）
    step_limit_rad: float = 0.2
    null_gain: float = 0.1
    restarts: int = 8
    seed: int = 0
    rot_weight: float = 0.3  # 旋转误差权重（米 / 弧度 的量纲折算）


@dataclass
class IkResult:
    q: np.ndarray
    success: bool
    pos_err_m: float
    rot_err_rad: float
    iterations: int
    manipulability: float


def _rot_err(Rc: np.ndarray, Rt: np.ndarray) -> np.ndarray:
    Re = Rt @ Rc.T
    c = max(-1.0, min(1.0, (float(np.trace(Re)) - 1) / 2))
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return w * th / (2 * np.sin(th)) if abs(np.sin(th)) > 1e-9 else w / 2


def jacobian(
    chain: KinematicChain, q: np.ndarray, position_only: bool, eps: float = 1e-6
) -> np.ndarray:
    T0 = chain.forward(q)
    p0, R0 = T0.translation_m, T0.rotation
    n = chain.num_joints
    J = np.zeros((3 if position_only else 6, n))
    for i in range(n):
        dq = q.copy()
        dq[i] += eps
        T = chain.forward(dq)
        J[:3, i] = (T.translation_m - p0) / eps
        if not position_only:
            J[3:, i] = _rot_err(R0, T.rotation) / eps
    return J


def manipulability(J: np.ndarray) -> float:
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def _solve_once(
    chain: KinematicChain,
    target: Transform,
    q0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    o: IkOptions,
    q_ref: np.ndarray | None,
) -> IkResult:
    q = np.clip(np.asarray(q0, float).copy(), lo, hi)
    mid = (lo + hi) / 2 if q_ref is None else np.asarray(q_ref, float)
    span = np.maximum(hi - lo, 1e-6)
    ep, er = np.inf, np.inf
    w = 0.0
    it = 0
    for it in range(1, o.max_iterations + 1):  # noqa: B007  循环后读取 it 作为迭代次数
        T = chain.forward(q)
        e_p = target.translation_m - T.translation_m
        ep = float(np.linalg.norm(e_p))
        if o.position_only:
            e = e_p
            er = 0.0
        else:
            e_r = _rot_err(T.rotation, target.rotation)
            er = float(np.linalg.norm(e_r))
            e = np.concatenate([e_p, o.rot_weight * e_r])
        if ep < o.tol_pos_m and (o.position_only or er < o.tol_rot_rad):
            break
        J = jacobian(chain, q, o.position_only)
        if not o.position_only:
            J[3:] *= o.rot_weight
        w = manipulability(J)
        lam2 = o.lambda0**2 * (1 - (w / o.w0) ** 2) if w < o.w0 else 1e-6
        JJt = J @ J.T + lam2 * np.eye(J.shape[0])
        Jp = J.T @ np.linalg.solve(JJt, np.eye(J.shape[0]))
        dq = Jp @ e
        # 零空间：远离限位 / 靠近参考姿态（梯度 = −(q − mid)/span²）
        grad = -(q - mid) / span**2
        dq += o.null_gain * (np.eye(len(q)) - Jp @ J) @ grad
        m = float(np.max(np.abs(dq)))
        if m > o.step_limit_rad:
            dq *= o.step_limit_rad / m
        q = np.clip(q + dq, lo, hi)
    ok = ep < max(o.tol_pos_m * 10, 1e-3) and (
        o.position_only or er < max(o.tol_rot_rad * 10, 1e-2)
    )
    return IkResult(q, ok, ep, er, it, w)


def solve(
    chain: KinematicChain,
    target: Transform,
    q_seed: VectorLike,
    lo: VectorLike,
    hi: VectorLike,
    options: IkOptions | None = None,
    q_ref: VectorLike | None = None,
) -> IkResult:
    o = options or IkOptions()
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    best = _solve_once(
        chain,
        target,
        np.asarray(q_seed, float),
        lo_a,
        hi_a,
        o,
        None if q_ref is None else np.asarray(q_ref),
    )
    if best.success:
        return best
    rng = np.random.default_rng(o.seed)
    for _ in range(o.restarts):
        r = _solve_once(
            chain,
            target,
            rng.uniform(lo_a, hi_a),
            lo_a,
            hi_a,
            o,
            None if q_ref is None else np.asarray(q_ref),
        )
        if r.success and (not best.success or r.pos_err_m < best.pos_err_m):
            best = r
            break
        if r.pos_err_m + r.rot_err_rad < best.pos_err_m + best.rot_err_rad:
            best = r
    return best


def solve_all(
    chain: KinematicChain,
    target: Transform,
    lo: Sequence[float],
    hi: Sequence[float],
    options: IkOptions | None = None,
    n_seeds: int = 16,
    dedup_rad: float = 0.1,
) -> list[IkResult]:
    """多组解（例如肘上 / 肘下），按可操作度降序。"""
    o = options or IkOptions()
    lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
    rng = np.random.default_rng(o.seed)
    sols: list[IkResult] = []
    for _ in range(n_seeds):
        r = _solve_once(chain, target, rng.uniform(lo_a, hi_a), lo_a, hi_a, o, None)
        if r.success and all(float(np.max(np.abs(r.q - s.q))) > dedup_rad for s in sols):
            sols.append(r)
    return sorted(sols, key=lambda s: -s.manipulability)
