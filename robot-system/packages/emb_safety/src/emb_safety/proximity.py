"""人员 / 障碍接近降速（差距 §2 功能安全）：按激光最近距离缩放允许速度（ISO 13482 / ISO/TS 15066 的速度与分离监控思路）。

规则（分区，越近越慢）：
- 距离 ≥ `slow_m`：不限（倍率 1）；
- `stop_m` ≤ 距离 < `slow_m`：线性降到 `min_scale`；
- 距离 < `stop_m`：倍率 0（停车；手臂同样只允许保持）。

只看运动方向附近的扇区（底盘）或全向（手臂在工作时，旁边有人就降速）。输出倍率由底盘安全过滤 / 手臂速度
限制使用。纯函数，可单元测试；真机上由安全监督进程以激光话题驱动。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProximityConfig:
    slow_m: float = 1.0
    stop_m: float = 0.35
    min_scale: float = 0.25
    sector_half_rad: float = math.radians(60)
    robot_radius_m: float = 0.25


def speed_scale(
    angles_rad: np.ndarray,
    ranges_m: np.ndarray,
    heading_rad: float | None,
    cfg: ProximityConfig | None = None,
) -> tuple[float, float]:
    """返回（速度倍率, 相关扇区内的最近净距）。`heading_rad` = 机体系运动方向；None = 全向。"""
    c = cfg or ProximityConfig()
    a = np.asarray(angles_rad, float)
    r = np.asarray(ranges_m, float)
    ok = np.isfinite(r) & (r > 0)
    if heading_rad is not None:
        d = np.abs(np.arctan2(np.sin(a - heading_rad), np.cos(a - heading_rad)))
        ok &= d <= c.sector_half_rad
    if not ok.any():
        return 1.0, math.inf
    dist = float(np.min(r[ok])) - c.robot_radius_m
    if dist >= c.slow_m:
        return 1.0, dist
    if dist < c.stop_m:
        return 0.0, dist
    s = c.min_scale + (1.0 - c.min_scale) * (dist - c.stop_m) / (c.slow_m - c.stop_m)
    return float(s), dist
