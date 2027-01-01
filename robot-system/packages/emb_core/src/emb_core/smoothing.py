"""轨迹平滑（产业级清单 1.1）：均匀三次 B 样条拟合路点 + 约束检查。

RRT 给出的是折线（路点拐角处速度不连续）；机械臂执行前用 B 样条拟合成 C² 连续曲线：
- `fit(waypoints, n_ctrl, smooth)`：最小二乘拟合控制点（端点固定），`smooth` 为二阶差分正则化；
- `BSpline.eval(u)` / `derivative(u, k)`：u ∈ [0, 1]；
- `max_deviation(path, spline)`：拟合曲线离原路点的最大偏差（碰撞安全：偏差需小于碰撞余量）；
- 时间化请用 `topp`（给路径 → 时间最优速度剖面）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.types import MatrixLike

_B = np.array([[-1, 3, -3, 1], [3, -6, 3, 0], [-3, 0, 3, 0], [1, 4, 1, 0]], float) / 6.0


@dataclass
class BSpline:
    ctrl: np.ndarray  # (m, d)，已含端点重复（钳制）

    @property
    def segments(self) -> int:
        return len(self.ctrl) - 3

    def _locate(self, u: float) -> tuple[int, float]:
        u = min(max(float(u), 0.0), 1.0)
        x = u * self.segments
        i = min(int(x), self.segments - 1)
        return i, x - i

    def eval(self, u: float) -> np.ndarray:
        i, t = self._locate(u)
        T = np.array([t**3, t**2, t, 1.0])
        out: np.ndarray = T @ _B @ self.ctrl[i : i + 4]
        return out

    def derivative(self, u: float, k: int = 1) -> np.ndarray:
        i, t = self._locate(u)
        if k == 1:
            T = np.array([3 * t**2, 2 * t, 1.0, 0.0])
        elif k == 2:
            T = np.array([6 * t, 2.0, 0.0, 0.0])
        else:
            raise ValueError("只支持一阶 / 二阶导数")
        out: np.ndarray = (T @ _B @ self.ctrl[i : i + 4]) * self.segments**k
        return out

    def sample(self, n: int) -> np.ndarray:
        return np.stack([self.eval(u) for u in np.linspace(0, 1, n)])


def _basis_matrix(us: np.ndarray, m: int) -> np.ndarray:
    """每个参数 u 在 m 个（钳制后）控制点上的权重。"""
    seg = m - 3
    A = np.zeros((len(us), m))
    for r, u in enumerate(us):
        x = min(max(u, 0.0), 1.0) * seg
        i = min(int(x), seg - 1)
        t = x - i
        A[r, i : i + 4] = np.array([t**3, t**2, t, 1.0]) @ _B
    return A


def fit(waypoints: MatrixLike, n_ctrl: int | None = None, smooth: float = 1e-3) -> BSpline:
    P = np.asarray(waypoints, float)
    if len(P) < 2:
        raise ValueError("至少 2 个路点")
    # 弦长参数化
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    us = d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(P))
    n_free = max(2, n_ctrl or len(P))
    # 钳制：首尾控制点各重复 3 次（均匀三次 B 样条在 u=0 / u=1 处精确过端点，且端点速度为 0）
    m = n_free + 6
    A = _basis_matrix(us, m)
    free = list(range(3, m - 3))
    A_fixed = A[:, :3].sum(1, keepdims=True) * P[0] + A[:, m - 3 :].sum(1, keepdims=True) * P[-1]
    Af = A[:, free]
    D = np.diff(np.eye(len(free)), 2, axis=0) if len(free) > 2 else np.zeros((0, len(free)))
    lhs = Af.T @ Af + smooth * D.T @ D
    rhs = Af.T @ (P - A_fixed)
    C = np.linalg.lstsq(lhs + 1e-9 * np.eye(len(free)), rhs, rcond=None)[0]
    ctrl = np.vstack([P[0], P[0], P[0], C, P[-1], P[-1], P[-1]])
    return BSpline(ctrl)


def max_deviation(waypoints: Sequence[Sequence[float]], spline: BSpline, n: int = 400) -> float:
    """原折线上每个点到样条采样点的最近距离的最大值。"""
    P = np.asarray(waypoints, float)
    S = spline.sample(n)
    pts = []
    for a, b in zip(P, P[1:]):
        for t in np.linspace(0, 1, 10):
            pts.append(a + t * (b - a))
    Q = np.asarray(pts)
    d = np.min(np.linalg.norm(Q[:, None, :] - S[None, :, :], axis=2), axis=1)
    return float(d.max())
