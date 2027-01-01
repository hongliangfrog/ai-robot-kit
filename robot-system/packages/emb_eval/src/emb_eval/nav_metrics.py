"""导航控制质量指标（控制导航待办 E1）：场景回归 / 控制器对比用。

    m = nav_metrics(trace, path, dt=0.05, clearance=lambda x, y: ..., optimal_length=L*)

- 横向误差：轨迹点到参考折线的距离（RMS / 最大 / P95）；
- 平顺性：线加速度 RMS、加加速度 RMS、角加速度 RMS（由轨迹差分，`dt` 为采样周期）；
- 安全：最小净空（`clearance(x, y)` 到最近障碍的距离）；
- 效率：实际路程、平均速度、SPL（Anderson 2018：成功 × 最优长度 / max(实际, 最优)）；
- 终点：位置误差、朝向误差。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def _seg_dist(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """点集 P (N, 2) 到线段集 (A, B)（各 (M, 2)）的最小距离 (N,)。"""
    AB = B - A
    L2 = np.maximum((AB**2).sum(1), 1e-12)
    AP = P[:, None, :] - A[None]
    t = np.clip((AP * AB[None]).sum(2) / L2[None], 0.0, 1.0)
    proj = A[None] + t[..., None] * AB[None]
    out: np.ndarray = np.linalg.norm(P[:, None, :] - proj, axis=2).min(axis=1)
    return out


def nav_metrics(
    trace: Sequence[Sequence[float]],
    path: Sequence[Sequence[float]],
    dt: float,
    clearance: Callable[[float, float], float] | None = None,
    success: bool = True,
    optimal_length: float | None = None,
    goal: Sequence[float] | None = None,
) -> dict[str, Any]:
    T = np.asarray(trace, float)
    P = np.asarray(path, float)[:, :2]
    out: dict[str, Any] = {"samples": int(len(T))}
    if len(T) == 0:
        return out
    xy = T[:, :2]
    if len(P) >= 2:
        e = _seg_dist(xy, P[:-1], P[1:])
        out.update(
            lateral_rms_m=float(np.sqrt(np.mean(e**2))),
            lateral_max_m=float(e.max()),
            lateral_p95_m=float(np.percentile(e, 95)),
        )
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1) if len(xy) > 1 else np.zeros(0)
    traveled = float(steps.sum())
    out["traveled_m"] = traveled
    out["mean_speed_m_s"] = traveled / max(dt * (len(T) - 1), 1e-9) if len(T) > 1 else 0.0
    if len(T) >= 3:
        v = np.diff(xy, axis=0) / dt
        a = np.diff(v, axis=0) / dt
        out["accel_rms_m_s2"] = float(np.sqrt(np.mean((a**2).sum(1))))
        if len(T) >= 4:
            j = np.diff(a, axis=0) / dt
            out["jerk_rms_m_s3"] = float(np.sqrt(np.mean((j**2).sum(1))))
        if T.shape[1] >= 3:
            yaw = np.unwrap(T[:, 2])
            w = np.diff(yaw) / dt
            out["ang_accel_rms_rad_s2"] = float(np.sqrt(np.mean((np.diff(w) / dt) ** 2)))
    if clearance is not None:
        out["min_clearance_m"] = float(min(clearance(float(x), float(y)) for x, y in xy))
    L = optimal_length
    if L is None and len(P) >= 2:
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    if L is not None:
        out["spl"] = float(success) * L / max(traveled, L, 1e-9)
    if goal is not None:
        out["goal_error_m"] = float(math.hypot(goal[0] - T[-1, 0], goal[1] - T[-1, 1]))
        if len(goal) > 2 and T.shape[1] >= 3:
            out["goal_yaw_error_rad"] = float(
                abs(math.atan2(math.sin(goal[2] - T[-1, 2]), math.cos(goal[2] - T[-1, 2])))
            )
    return out


def compare(
    results: dict[str, dict[str, Any]],
    keys: Sequence[str] = ("lateral_rms_m", "jerk_rms_m_s3", "min_clearance_m", "spl"),
) -> str:
    """多个控制器的指标对比表（Markdown）。"""
    lines = ["| 控制器 | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, m in results.items():
        cells = [f"{m[k]:.3f}" if isinstance(m.get(k), (int, float)) else "—" for k in keys]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
