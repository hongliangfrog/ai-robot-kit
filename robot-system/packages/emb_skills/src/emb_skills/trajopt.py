"""关节空间轨迹优化（控制导航待办 P5，CHOMP 式：Ratliff 2009）。

输入 RRT-Connect + 捷径平滑后的折线路点，重采样成 N 个点后优化：

    min  w_s · Σ‖q[k+1] − q[k]‖²               （速度平滑项：等价于最短、均匀的路径）
       + w_o · Σ c(q[k])                          （障碍项：c = max(0, ε − clearance)²）

- 梯度：平滑项解析（一阶差分矩阵），障碍项数值差分（clearance 由 `CollisionChecker.clearance` 给出，
  只对 clearance < ε 的点求，省时间）；
- 协变更新：Δq = −η · A⁻¹ ∇（A = 平滑项的 Hessian，CHOMP 的关键：更新在轨迹上"平滑扩散"，不会产生尖刺）；
- 端点固定、每步投影回关节限位；
- 结果逐段复核碰撞（`segment_free`），任一段碰撞 → 返回 None（调用方用原路点）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_skills.arm_planner import CollisionChecker


@dataclass(frozen=True)
class TrajOptConfig:
    n_points: int = 30
    iterations: int = 60
    w_smooth: float = 1.0
    w_obstacle: float = 20.0
    epsilon_m: float = 0.05  # 希望的净空（超过该距离的点不受障碍项影响）
    step: float = 0.05
    fd_eps: float = 1e-3
    max_step_rad: float = 0.03
    check_resolution_rad: float = 0.03


def resample(waypoints: Sequence[np.ndarray], n: int) -> np.ndarray:
    W = np.asarray(waypoints, float)
    if len(W) == 1:
        return np.repeat(W, n, axis=0)
    seg = np.max(np.abs(np.diff(W, axis=0)), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(W[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, W[:, j]) for j in range(W.shape[1])], axis=1)


def _smooth_matrix(n_inner: int) -> np.ndarray:
    """内部点的一阶差分 KᵀK（端点固定）。"""
    K = np.zeros((n_inner + 1, n_inner))
    for i in range(n_inner):
        K[i, i] = 1.0
        K[i + 1, i] = -1.0
    return K.T @ K


def optimize(
    waypoints: Sequence[np.ndarray],
    cc: CollisionChecker,
    lo: np.ndarray,
    hi: np.ndarray,
    cfg: TrajOptConfig | None = None,
) -> np.ndarray | None:
    c = cfg or TrajOptConfig()
    Q = resample(waypoints, max(3, c.n_points))
    n, d = Q.shape
    if n < 3:
        return Q
    A = _smooth_matrix(n - 2) * 2.0 + 1e-6 * np.eye(n - 2)  # Σ‖Δq‖² 的 Hessian
    Ainv = np.linalg.inv(A)

    def obstacle_cost(q: np.ndarray) -> float:
        cl = cc.clearance(q)
        return max(0.0, c.epsilon_m - cl) ** 2

    for _ in range(c.iterations):
        inner = Q[1:-1]
        # 平滑梯度：一阶差分的梯度 = A · q_inner + 边界项
        grad_s = A @ inner
        grad_s[0] -= 2.0 * Q[0]
        grad_s[-1] -= 2.0 * Q[-1]
        grad_o = np.zeros_like(inner)
        any_obs = False
        for k in range(len(inner)):
            base = obstacle_cost(inner[k])
            if base <= 0:
                continue
            any_obs = True
            for j in range(d):
                qp = inner[k].copy()
                qp[j] += c.fd_eps
                grad_o[k, j] = (obstacle_cost(qp) - base) / c.fd_eps
        g = c.w_smooth * grad_s + c.w_obstacle * grad_o
        dq = -c.step * (Ainv @ g)
        m = float(np.max(np.abs(dq))) if dq.size else 0.0
        if m > c.max_step_rad:  # 单步限幅（A⁻¹ 会放大梯度，避免一步跳太远）
            dq *= c.max_step_rad / m
        Q[1:-1] = np.clip(inner + dq, lo[:d], hi[:d])
        if not any_obs and float(np.max(np.abs(dq))) < 1e-5:
            break
    for a, b in zip(Q[:-1], Q[1:]):
        if not cc.segment_free(a, b, c.check_resolution_rad):
            return None
    return Q
