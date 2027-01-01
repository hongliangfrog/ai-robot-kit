"""充电桩精对准（产业级清单 1.5）：激光识别充电桩特征 → 视觉伺服式闭环靠桩。

导航只能把机器人带到充电桩前 ±5 cm / ±5°；充电触点需要 ±1 cm。扫地机 / 服务机器人的通用做法：
1. **识别**：充电桩背板上一个 V 形凹槽（两段夹角已知的直线），在机器人前方扇区的激光点里做两条直线拟合
   （分段 RANSAC），交点 = 桩中心，角平分线 = 桩朝向；
2. **伺服**：以桩坐标系为目标，比例控制 (vx, vy, wz)：先对正角度与横向，再低速前进；
   距离 < `contact_m` 或底盘报告充电电流 → 完成；
3. **超时 / 丢失**：连续 `lost_frames` 帧看不到 V 形 → 后退重试（最多 `retries` 次）。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class DockConfig:
    v_angle_rad: float = math.radians(120)  # V 形两边的夹角
    sector_rad: float = math.radians(50)
    max_range_m: float = 1.5
    line_tol_m: float = 0.008
    min_pts: int = 8
    k_lat: float = 1.2
    k_yaw: float = 1.5
    v_approach: float = 0.05
    align_tol_m: float = 0.01
    align_tol_rad: float = math.radians(2)
    contact_m: float = 0.02
    stop_offset_m: float = 0.25  # 桩中心到机器人中心的目标距离（机器人半径 + 触点）
    lost_frames: int = 5
    retries: int = 2


@dataclass
class DockPose:
    x: float  # 桩中心在机器人系
    y: float
    yaw: float  # 桩朝向（指向机器人）在机器人系
    residual: float


def _fit_line(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    c = P.mean(0)
    _, v = np.linalg.eigh((P - c).T @ (P - c))
    d = v[:, 1]
    n = v[:, 0]
    res = float(np.sqrt(np.mean(((P - c) @ n) ** 2)))
    return c, d, res


def detect_v(
    angles: np.ndarray, ranges: np.ndarray, cfg: DockConfig | None = None, rng_seed: int = 0
) -> DockPose | None:
    c = cfg or DockConfig()
    a, r = np.asarray(angles, float), np.asarray(ranges, float)
    ok = np.isfinite(r) & (r < c.max_range_m) & (np.abs(a) < c.sector_rad)
    P = np.column_stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])])
    if len(P) < 2 * c.min_pts:
        return None
    order = np.argsort(np.arctan2(P[:, 1], P[:, 0]))
    P = P[order]
    best: DockPose | None = None
    # 在扫描顺序上找分割点：左右两段各自拟合直线，夹角接近 V 形夹角
    for k in range(c.min_pts, len(P) - c.min_pts):
        c1, d1, r1 = _fit_line(P[:k])
        c2, d2, r2 = _fit_line(P[k:])
        if r1 > c.line_tol_m or r2 > c.line_tol_m:
            continue
        ang = math.acos(min(1.0, abs(float(d1 @ d2))))
        inner = math.pi - ang
        if abs(inner - c.v_angle_rad) > math.radians(12) and abs(
            ang - c.v_angle_rad
        ) > math.radians(12):
            continue
        A = np.column_stack([d1, -d2])
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        t = np.linalg.solve(A, c2 - c1)
        apex = c1 + t[0] * d1
        # 两边方向指向远离顶点的一侧，角平分线反向即桩朝向（指向机器人）
        e1 = d1 if float((c1 - apex) @ d1) > 0 else -d1
        e2 = d2 if float((c2 - apex) @ d2) > 0 else -d2
        bis = e1 + e2
        yaw = math.atan2(bis[1], bis[0])
        cand = DockPose(float(apex[0]), float(apex[1]), yaw, r1 + r2)
        if best is None or cand.residual < best.residual:
            best = cand
    return best


def servo(dock: DockPose, cfg: DockConfig | None = None) -> tuple[float, float, float, bool]:
    """机器人系下的速度指令 (vx, vy, wz, 是否到位)。目标：桩在正前方 stop_offset 处，机器人朝向桩（桩朝向指向机器人 = π）。"""
    c = cfg or DockConfig()
    yaw_err = math.atan2(math.sin(dock.yaw - math.pi), math.cos(dock.yaw - math.pi))
    lat = dock.y
    dist = dock.x - c.stop_offset_m
    wz = -c.k_yaw * yaw_err
    vy = c.k_lat * lat
    aligned = abs(lat) < c.align_tol_m * 3 and abs(yaw_err) < c.align_tol_rad * 3
    vx = min(c.v_approach, max(0.0, dist)) if aligned else 0.0
    done = abs(dist) < c.contact_m and abs(lat) < c.align_tol_m and abs(yaw_err) < c.align_tol_rad
    return (0.0, 0.0, 0.0, True) if done else (vx, vy, wz, False)


def _not_charging() -> bool:
    return False


@dataclass
class DockingController:
    scan: Callable[[], tuple[np.ndarray, np.ndarray]]
    send: Callable[[float, float, float], None]
    charging: Callable[[], bool] = _not_charging
    config: DockConfig = field(default_factory=DockConfig)

    def run(
        self, max_steps: int = 600, back_up: Callable[[], None] | None = None
    ) -> tuple[bool, str]:
        c = self.config
        lost = 0
        tries = 0
        for _ in range(max_steps):
            if self.charging():
                self.send(0.0, 0.0, 0.0)
                return True, "charging"
            d = detect_v(*self.scan(), c)
            if d is None:
                lost += 1
                self.send(0.0, 0.0, 0.0)
                if lost >= c.lost_frames:
                    tries += 1
                    if tries > c.retries:
                        return False, "dock_not_found"
                    if back_up is not None:
                        back_up()
                    lost = 0
                continue
            lost = 0
            vx, vy, wz, done = servo(d, c)
            self.send(vx, vy, wz)
            if done:
                self.send(0.0, 0.0, 0.0)
                return True, "aligned"
        self.send(0.0, 0.0, 0.0)
        return False, "timeout"
