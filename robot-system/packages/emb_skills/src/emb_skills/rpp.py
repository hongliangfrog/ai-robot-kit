"""调节纯追踪 RPP（控制导航待办 C3，Macenski 2023 / Nav2 Regulated Pure Pursuit）。

输出 (vx, 0, wz)（差速与全向底盘都可执行；全向的侧移由纯追踪 `PathFollower` 负责，RPP 走"车式"）：
- 自适应前视：L = clamp(v · lookahead_time, L_min, L_max)；
- 曲率 κ = 2·y_L / L²（前视点在机体系的横向偏移），wz = v·κ；
- 调速（取最小）：
  - 曲率调速：转弯半径 < `regulated_min_radius` 时 v ∝ R；
  - 代价调速：机器人所在处代价 > 阈值时按 `cost_scaling_gain` 降速（窄通道慢走）；
  - 接近终点：剩余距离 < `approach_dist` 时 v ∝ 剩余距离（不低于 `approach_min_v`）；
- 原地转向：前视点方向与车头偏差 > `rotate_to_heading_min_angle` 时原地转（避免大弧线绕行）；
- 碰撞前视：沿当前指令前向仿真 `max_allowed_time_to_collision` 秒，碰 LETHAL → 返回 None（交给纯追踪 / 恢复）。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

LETHAL = 253


@dataclass(frozen=True)
class RppConfig:
    desired_v: float = 0.3
    lookahead_time: float = 1.5
    min_lookahead: float = 0.3
    max_lookahead: float = 0.9
    w_max: float = 1.2
    regulated_min_radius: float = 0.9
    min_regulated_v: float = 0.05
    cost_threshold: int = 60  # 机器人所在处代价 ≥ 该值开始降速（膨胀层的中段）
    cost_scaling_gain: float = 1.0
    approach_dist: float = 0.6
    approach_min_v: float = 0.05
    rotate_to_heading_min_angle: float = 0.8
    rotate_w: float = 0.8
    max_allowed_time_to_collision: float = 1.0
    sim_dt: float = 0.1
    allow_reverse: bool = False


def _project(path: np.ndarray, p: np.ndarray) -> tuple[int, float]:
    """机器人在折线上的投影：返回 (线段索引 i, 线段参数 t ∈ [0, 1])（取距离最近的线段）。"""
    best = (math.inf, 0, 0.0)
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float((p - a) @ ab) / L2))
        d = float(np.linalg.norm(a + t * ab - p))
        if d < best[0]:
            best = (d, i, t)
    return best[1], best[2]


def _lookahead_point(path: np.ndarray, p: np.ndarray, L: float) -> np.ndarray:
    """从投影点**沿路径向前**找第一个离机器人 ≥ L 的点（线段上插值）。

    从投影点所在线段开始搜索：只用"最近路点"起步时，机器人在长线段中间，最近路点是身后的起点，
    会把前视点插值到身后那一段，导致原地打转。"""
    i, t = _project(path, p)
    for j in range(i, len(path) - 1):
        a = path[j] if j > i else path[i] + t * (path[i + 1] - path[i])
        b = path[j + 1]
        if np.linalg.norm(b - p) < L:
            continue
        ab = b - a
        f = a - p
        A, B, C = float(ab @ ab), 2 * float(f @ ab), float(f @ f) - L * L
        disc = B * B - 4 * A * C
        if A > 1e-12 and disc >= 0:
            s = (-B + math.sqrt(disc)) / (2 * A)
            out: np.ndarray = a + min(1.0, max(0.0, s)) * ab
            return out
        return np.asarray(b)
    return np.asarray(path[-1])


def remaining_length(path: np.ndarray, p: np.ndarray) -> float:
    i, t = _project(path, p)
    proj = path[i] + t * (path[i + 1] - path[i])
    rest = (
        float(np.linalg.norm(np.diff(path[i + 1 :], axis=0), axis=1).sum())
        if i + 1 < len(path) - 1
        else 0.0
    )
    return float(np.linalg.norm(path[i + 1] - proj) + rest)


def command(
    pose: tuple[float, float, float],
    vel: tuple[float, float, float],
    path: Sequence[Sequence[float]],
    cost_fn: Callable[[float, float], int] | None = None,
    cfg: RppConfig | None = None,
) -> tuple[float, float, float] | None:
    c = cfg or RppConfig()
    P = np.asarray(path, float)[:, :2]
    if len(P) < 2:
        return None
    x, y, th = pose
    p = np.array([x, y])
    v_now = abs(float(vel[0]))
    L = min(c.max_lookahead, max(c.min_lookahead, v_now * c.lookahead_time))
    tgt = _lookahead_point(P, p, L)
    dx, dy = tgt - p
    cs, sn = math.cos(th), math.sin(th)
    xl, yl = cs * dx + sn * dy, -sn * dx + cs * dy  # 机体系
    ang = math.atan2(yl, xl)
    rem = remaining_length(P, p)
    # 原地转向（前视点在身后 / 侧后方）
    if abs(ang) > c.rotate_to_heading_min_angle and not (c.allow_reverse and xl < 0):
        wz = math.copysign(min(c.rotate_w, c.w_max), ang)
        return (0.0, 0.0, wz) if _safe(pose, (0.0, 0.0, wz), cost_fn, c) else None
    d2 = xl * xl + yl * yl
    kappa = 2.0 * yl / d2 if d2 > 1e-9 else 0.0
    v = c.desired_v
    # 曲率调速
    if abs(kappa) > 1e-9 and 1.0 / abs(kappa) < c.regulated_min_radius:
        v *= (1.0 / abs(kappa)) / c.regulated_min_radius
    # 代价调速
    if cost_fn is not None:
        cost = cost_fn(x, y)
        if cost >= c.cost_threshold and cost < LETHAL:
            frac = (cost - c.cost_threshold) / max(LETHAL - c.cost_threshold, 1)
            v *= max(0.0, 1.0 - c.cost_scaling_gain * frac)
    v = max(v, c.min_regulated_v)
    # 接近终点
    if rem < c.approach_dist:
        v = min(v, max(c.approach_min_v, c.desired_v * rem / c.approach_dist))
    if c.allow_reverse and xl < 0:
        v = -v
    wz = max(-c.w_max, min(c.w_max, v * kappa))
    if abs(v * kappa) > c.w_max and abs(kappa) > 1e-9:
        v = math.copysign(c.w_max / abs(kappa), v)  # 角速度饱和时按曲率回算线速度（保持路径）
    cmd = (float(v), 0.0, float(wz))
    return cmd if _safe(pose, cmd, cost_fn, c) else None


def _safe(
    pose: tuple[float, float, float],
    cmd: tuple[float, float, float],
    cost_fn: Callable[[float, float], int] | None,
    c: RppConfig,
) -> bool:
    if cost_fn is None:
        return True
    x, y, th = pose
    vx, vy, wz = cmd
    for _ in range(max(1, int(c.max_allowed_time_to_collision / c.sim_dt))):
        thm = th + wz * c.sim_dt / 2
        x += (math.cos(thm) * vx - math.sin(thm) * vy) * c.sim_dt
        y += (math.sin(thm) * vx + math.cos(thm) * vy) * c.sim_dt
        th += wz * c.sim_dt
        if cost_fn(x, y) >= LETHAL:
            return False
    return True
