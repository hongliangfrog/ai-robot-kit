"""全局路径平滑（产业级清单 1.5，Nav2 Smoother / 混合 A* 后处理的做法）。

A* 在栅格上给出锯齿状折线；直接跟踪会左右摆。平滑目标（逐点梯度下降，端点固定）：

    min Σ w_s ‖x_{i-1} − 2x_i + x_{i+1}‖²   （平滑项）
      + Σ w_o · max(0, d_max − dist(x_i))²    （离障碍项，dist 来自距离场）
      + Σ w_d ‖x_i − x_i⁰‖²                    （贴近原路径，防止被拉进障碍）

- 每步后检查新点仍在自由区（距离 > 半径），否则回退该点；
- 曲率约束：`max_curvature`（1/m）超出时加大平滑权重重做该段；
- `resample(path, step)`：等弧长重采样（跟踪器需要均匀路点）。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

DistFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def resample(path: Sequence[Sequence[float]], step: float) -> np.ndarray:
    P = np.asarray(path, float)
    if len(P) < 2:
        return P
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(2, int(np.ceil(d[-1] / step)) + 1)
    s = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(s, d, P[:, 0]), np.interp(s, d, P[:, 1])])


def curvature(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, float)
    k = np.zeros(len(P))
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
        area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        den = ab * bc * ca
        k[i] = 2 * area2 / den if den > 1e-12 else 0.0
    return k


def smooth(
    path: Sequence[Sequence[float]],
    dist: DistFn | None = None,
    robot_radius: float = 0.27,
    d_max: float = 0.6,
    w_smooth: float = 0.5,
    w_obs: float = 0.3,
    w_data: float = 0.1,
    iterations: int = 200,
    step: float = 0.1,
    max_curvature: float | None = None,
    grad_step: float = 0.05,
) -> np.ndarray:
    """`grad_step`：距离场梯度的差分步长（取距离场栅格分辨率；默认 5 cm）。"""
    X0 = np.asarray(path, float)
    if len(X0) < 3:
        return X0.copy()
    X = X0.copy()
    eps = 1e-3
    for _ in range(iterations):
        g = np.zeros_like(X)
        lap = X[:-2] - 2 * X[1:-1] + X[2:]
        # 平滑项 Σ w‖lap_i‖² 的梯度：对 x_{i-1}、x_{i+1} 为 2w·lap，对 x_i 为 −4w·lap
        g[1:-1] += -4 * w_smooth * lap
        g[:-2] += 2 * w_smooth * lap
        g[2:] += 2 * w_smooth * lap
        g[1:-1] += 2 * w_data * (X[1:-1] - X0[1:-1])
        if dist is not None:
            xs, ys = X[1:-1, 0], X[1:-1, 1]
            d0 = dist(xs, ys)
            # 距离场通常是栅格查表（分段常数）：±1 mm 的中心差分要么是 0，要么在格边界上是 ±Δ/2mm 的尖峰
            # （5 cm 栅格 → 梯度 25，单个点被猛推一下形成折角）。差分步长取半个栅格，并把梯度限幅到 ≤ 1（距离场的真实上界）
            h = max(eps, 0.5 * grad_step)
            gx = (dist(xs + h, ys) - dist(xs - h, ys)) / (2 * h)
            gy = (dist(xs, ys + h) - dist(xs, ys - h)) / (2 * h)
            nrm = np.maximum(np.hypot(gx, gy), 1.0)
            gx, gy = gx / nrm, gy / nrm
            pen = np.maximum(0.0, d_max - d0)
            g[1:-1, 0] += -2 * w_obs * pen * gx
            g[1:-1, 1] += -2 * w_obs * pen * gy
        g[0] = g[-1] = 0.0
        Xn = X - step * g
        if dist is not None:
            ok = dist(Xn[:, 0], Xn[:, 1]) > robot_radius
            ok[0] = ok[-1] = True
            Xn[~ok] = X[~ok]
        X = Xn
    if max_curvature is not None and float(curvature(X).max()) > max_curvature:
        return smooth(
            X,
            dist,
            robot_radius,
            d_max,
            w_smooth * 2,
            w_obs,
            w_data,
            iterations,
            step,
            None,
            grad_step,
        )
    return X
