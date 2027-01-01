"""局部规划 DWA（产业级清单 1.5，Fox 1997 / Nav2 DWB 的结构）。

每个控制周期：
1. 动态窗口：当前速度 ± 加速度 × dt 与速度上限的交集，在 (vx, [vy,] wz) 上均匀采样；
2. 前向仿真 `sim_time_s` 秒（匀速圆弧）；
3. 打分（越小越好）：
   - `path`：轨迹终点离全局路径的距离；
   - `goal`：终点离局部目标（全局路径前方 `lookahead_m` 处）的距离；
   - `obstacle`：轨迹上的最大代价地图代价（碰 LETHAL → 丢弃）；
   - `speed`：(v_max − |v|)，偏好走快；
   - `heading`：终点朝向与路径切向的偏差；
4. 选最优；全被丢弃 → 返回 None（交给恢复行为）。

代价函数通过 `cost_fn(x, y) -> 0 ~ 254` 注入（`costmap.LayeredCostmap.cost`）。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

LETHAL = 253  # costmap.INSCRIBED：机器人中心进入该代价即必然碰撞


@dataclass(frozen=True)
class DwaConfig:
    v_max: float = 0.3
    v_min: float = -0.05
    vy_max: float = 0.0  # 全向底盘设为 > 0
    w_max: float = 1.0
    acc_v: float = 0.8
    acc_w: float = 2.0
    dt: float = 0.1
    sim_time_s: float = 1.5
    samples_v: int = 7
    samples_vy: int = 1
    samples_w: int = 15
    lookahead_m: float = 0.8
    w_path: float = 1.0
    w_goal: float = 1.5
    w_obstacle: float = 0.02
    w_speed: float = 0.3
    w_heading: float = 0.3


@dataclass
class DwaResult:
    vx: float
    vy: float
    wz: float
    score: float
    trajectory: np.ndarray
    candidates: int
    rejected: int


def _simulate(
    pose: tuple[float, float, float], v: tuple[float, float, float], t: float, dt: float
) -> np.ndarray:
    x, y, th = pose
    vx, vy, wz = v
    pts = []
    for _ in range(max(1, int(t / dt))):
        th_m = th + wz * dt / 2
        c, s = math.cos(th_m), math.sin(th_m)
        x += (c * vx - s * vy) * dt
        y += (s * vx + c * vy) * dt
        th += wz * dt
        pts.append((x, y, th))
    return np.asarray(pts)


def _nearest_on_path(path: np.ndarray, p: np.ndarray) -> tuple[int, float]:
    d = np.linalg.norm(path - p, axis=1)
    i = int(np.argmin(d))
    return i, float(d[i])


def plan(
    pose: tuple[float, float, float],
    vel: tuple[float, float, float],
    path: Sequence[Sequence[float]],
    cost_fn: Callable[[float, float], int],
    cfg: DwaConfig | None = None,
) -> DwaResult | None:
    c = cfg or DwaConfig()
    P = np.asarray(path, float)[:, :2]
    if len(P) == 0:
        return None
    i0, _ = _nearest_on_path(P, np.array(pose[:2]))
    # 局部目标：从最近点沿路径前进 lookahead
    acc = 0.0
    j = i0
    while j + 1 < len(P) and acc < c.lookahead_m:
        acc += float(np.linalg.norm(P[j + 1] - P[j]))
        j += 1
    goal = P[j]
    tangent = P[min(j, len(P) - 1)] - P[max(j - 1, 0)]
    path_yaw = math.atan2(tangent[1], tangent[0]) if np.linalg.norm(tangent) > 1e-9 else pose[2]
    vx0, vy0, w0 = vel
    vs = np.linspace(
        max(c.v_min, vx0 - c.acc_v * c.dt), min(c.v_max, vx0 + c.acc_v * c.dt), c.samples_v
    )
    vys = (
        np.linspace(
            max(-c.vy_max, vy0 - c.acc_v * c.dt),
            min(c.vy_max, vy0 + c.acc_v * c.dt),
            max(1, c.samples_vy),
        )
        if c.vy_max > 0
        else np.array([0.0])
    )
    ws = np.linspace(
        max(-c.w_max, w0 - c.acc_w * c.dt), min(c.w_max, w0 + c.acc_w * c.dt), c.samples_w
    )
    best: DwaResult | None = None
    n = rej = 0
    for v in vs:
        for vy in vys:
            for w in ws:
                n += 1
                traj = _simulate(pose, (float(v), float(vy), float(w)), c.sim_time_s, c.dt)
                costs = [cost_fn(float(x), float(y)) for x, y, _ in traj]
                mx = max(costs)
                if mx >= LETHAL:
                    rej += 1
                    continue
                end = traj[-1]
                _, dpath = _nearest_on_path(P, end[:2])
                dgoal = float(np.linalg.norm(end[:2] - goal))
                dh = abs(math.atan2(math.sin(end[2] - path_yaw), math.cos(end[2] - path_yaw)))
                sp = c.v_max - math.hypot(float(v), float(vy))
                score = (
                    c.w_path * dpath
                    + c.w_goal * dgoal
                    + c.w_obstacle * mx
                    + c.w_speed * sp
                    + c.w_heading * dh
                )
                if best is None or score < best.score:
                    best = DwaResult(float(v), float(vy), float(w), score, traj, 0, 0)
    if best is None:
        return None
    best.candidates, best.rejected = n, rej
    return best
