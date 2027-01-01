"""数值逆运动学（ADR-0018）。

- 雅可比：转动关节的解析公式 J_i = [z_i × (p_tcp - p_i); z_i]（基座坐标系，线速度在前）。
- 求解：阻尼最小二乘（Levenberg-Marquardt 风格的自适应阻尼）
      Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
  每步后投影到关节限位内；误差下降则减小阻尼，上升则回退并增大阻尼。
- 失败语义：不收敛时返回 `IKResult(success=False, ...)`，**不抛异常、也不返回"凑合"的解**；
  调用方（专家、经典抓取基线）必须检查 `success`。
- `position_only=True` 时只约束位置（欠驱动机械臂，如 SO-101 的 5 自由度只能约束部分姿态）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.errors import ValidationError
from emb_core.geometry import Transform, axis_angle_to_matrix, so3_log
from emb_core.kinematics import KinematicChain
from emb_core.types import FloatArray, as_vector


def frames(
    chain: KinematicChain, q_rad: Sequence[float] | FloatArray
) -> tuple[FloatArray, FloatArray, Transform]:
    """返回每个关节在基座坐标系中的位置 (n, 3)、转轴 (n, 3)，以及 T_base_tcp。"""
    q = as_vector(q_rad, "q_rad", chain.num_joints)
    rot = np.eye(3)
    trans = np.zeros(3)
    origins = np.zeros((chain.num_joints, 3))
    axes = np.zeros((chain.num_joints, 3))
    for i, (joint, angle) in enumerate(zip(chain.joints, q, strict=True)):
        trans = rot @ joint.origin.translation_m + trans
        rot = rot @ joint.origin.rotation
        origins[i] = trans
        axes[i] = rot @ joint.axis
        rot = rot @ axis_angle_to_matrix(joint.axis, float(angle))
    tcp_t = rot @ chain.tool.translation_m + trans
    tcp_r = rot @ chain.tool.rotation
    return origins, axes, Transform(tcp_r, tcp_t)


def jacobian(chain: KinematicChain, q_rad: Sequence[float] | FloatArray) -> FloatArray:
    """几何雅可比 (6, n)：前三行线速度，后三行角速度（基座坐标系）。"""
    origins, axes, tcp = frames(chain, q_rad)
    p = tcp.translation_m
    J = np.zeros((6, chain.num_joints))
    for i in range(chain.num_joints):
        J[:3, i] = np.cross(axes[i], p - origins[i])
        J[3:, i] = axes[i]
    return J


def pose_error(current: Transform, target: Transform) -> FloatArray:
    """位姿误差 (6,)：[位置误差；旋转误差（旋转向量，基座坐标系）]。"""
    e = np.zeros(6)
    e[:3] = target.translation_m - current.translation_m
    e[3:] = so3_log(target.rotation @ current.rotation.T)
    return e


@dataclass(frozen=True)
class IKResult:
    q_rad: FloatArray
    success: bool
    iterations: int
    position_error_m: float
    rotation_error_rad: float
    reason: str = ""


@dataclass(frozen=True)
class IKOptions:
    max_iterations: int = 200
    position_tolerance_m: float = 1e-4
    rotation_tolerance_rad: float = 1e-3
    initial_damping: float = 1e-2
    max_step_rad: float = 0.3
    rotation_weight: float = 0.3  # 旋转误差（rad）相对位置误差（m）的权重
    position_only: bool = False


def solve_ik(
    chain: KinematicChain,
    target: Transform,
    q_init_rad: Sequence[float] | FloatArray,
    lower_rad: Sequence[float] | FloatArray | None = None,
    upper_rad: Sequence[float] | FloatArray | None = None,
    options: IKOptions | None = None,
) -> IKResult:
    """求解 T_base_tcp = target。"""
    opt = options or IKOptions()
    n = chain.num_joints
    q = np.array(as_vector(q_init_rad, "q_init_rad", n))
    lo = (
        np.full(n, -np.inf)
        if lower_rad is None
        else np.asarray(as_vector(lower_rad, "lower_rad", n))
    )
    hi = (
        np.full(n, np.inf)
        if upper_rad is None
        else np.asarray(as_vector(upper_rad, "upper_rad", n))
    )
    if np.any(lo > hi):
        raise ValidationError("逆运动学限位下限大于上限")
    q = np.clip(q, lo, hi)
    rows = slice(0, 3) if opt.position_only else slice(0, 6)
    weights = np.array(
        [1.0, 1.0, 1.0, opt.rotation_weight, opt.rotation_weight, opt.rotation_weight]
    )[rows]

    def evaluate(qv: FloatArray) -> tuple[FloatArray, float, float, float]:
        e = pose_error(chain.forward(qv), target)
        pe, re = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
        cost = float(np.sum((weights * e[rows]) ** 2))
        return e, pe, re, cost

    def converged(pe: float, re: float) -> bool:
        return pe < opt.position_tolerance_m and (
            opt.position_only or re < opt.rotation_tolerance_rad
        )

    e, pe, re, cost = evaluate(q)
    lam = opt.initial_damping
    for it in range(1, opt.max_iterations + 1):
        if converged(pe, re):
            return IKResult(q, True, it - 1, pe, re)
        J = jacobian(chain, q)[rows] * weights[:, None]
        err = e[rows] * weights
        JJt = J @ J.T
        dq = J.T @ np.linalg.solve(JJt + (lam**2) * np.eye(JJt.shape[0]), err)
        step = float(np.max(np.abs(dq)))
        if step > opt.max_step_rad:
            dq *= opt.max_step_rad / step
        q_new = np.clip(q + dq, lo, hi)
        e_new, pe_new, re_new, cost_new = evaluate(q_new)
        if cost_new < cost:
            q, e, pe, re, cost = q_new, e_new, pe_new, re_new, cost_new
            lam = max(lam * 0.5, 1e-6)
        else:
            lam = min(lam * 4.0, 1e3)
            if lam >= 1e3:
                break  # 陷入局部极小或目标在限位外
    if converged(pe, re):
        return IKResult(q, True, opt.max_iterations, pe, re)
    return IKResult(q, False, opt.max_iterations, pe, re, reason="not_converged")


def solve_ik_multistart(
    chain: KinematicChain,
    target: Transform,
    q_init_rad: Sequence[float] | FloatArray,
    lower_rad: Sequence[float] | FloatArray,
    upper_rad: Sequence[float] | FloatArray,
    options: IKOptions | None = None,
    restarts: int = 8,
    seed: int = 0,
) -> IKResult:
    """多起点求解：先从 `q_init_rad` 出发，失败后在限位内随机重启。返回离初值最近的成功解。"""
    best = solve_ik(chain, target, q_init_rad, lower_rad, upper_rad, options)
    if best.success:
        return best
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lower_rad, dtype=np.float64), np.asarray(upper_rad, dtype=np.float64)
    q0 = np.asarray(q_init_rad, dtype=np.float64)
    successes: list[IKResult] = []
    for _ in range(restarts):
        r = solve_ik(chain, target, rng.uniform(lo, hi), lo, hi, options)
        if r.success:
            successes.append(r)
        elif r.position_error_m < best.position_error_m:
            best = r
    if successes:
        return min(successes, key=lambda r: float(np.linalg.norm(r.q_rad - q0)))
    return best
