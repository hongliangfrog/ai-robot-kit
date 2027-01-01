"""手臂工作区人员入侵检测（产品待办 P2；ISO/TS 15066 速度与分离监控的简化版）。

头部深度相机看得到手臂前方。点云中出现在手臂工作区（肩部为中心的圆柱）内、
又不属于已知物体 / 台面 / 手臂自身的点 → 有东西（多半是人手）伸进来了：

- 距离 TCP ≥ `slow_m`：不限速；
- `stop_m` ≤ 距离 < `slow_m`：线性降速到 `min_scale`；
- 距离 < `stop_m`：倍率 0（手臂只保持，不继续动）。

输出倍率由 `SafetyChain.set_speed_scale` 施加（只能收紧）。纯 numpy，输入是世界系点云，
由应用层每 0.1 ~ 0.2 s 调用一次（`ArmZoneMonitor.update`），保持最近一次结果。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.types import FloatArray


@dataclass(frozen=True)
class ArmZoneConfig:
    radius_m: float = 0.45  # 工作区半径（肩部为中心，水平）
    z_min_m: float = 0.4  # 工作区高度范围（世界系）
    z_max_m: float = 1.6
    slow_m: float = 0.35  # 入侵点离 TCP 的距离
    stop_m: float = 0.15
    min_scale: float = 0.2
    min_points: int = 40  # 少于它当作噪声
    self_radius_m: float = 0.06  # 离手臂连杆这么近的点属于手臂自身


@dataclass
class ZoneVerdict:
    scale: float
    nearest_m: float
    points: int


class ArmZoneMonitor:
    def __init__(
        self,
        config: ArmZoneConfig | None = None,
        apply_scale: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config or ArmZoneConfig()
        self.apply_scale = apply_scale
        self.last = ZoneVerdict(1.0, math.inf, 0)

    def evaluate(
        self,
        points_world: FloatArray,
        shoulders_xy: Sequence[Sequence[float]],
        tcps: Sequence[Sequence[float]],
        arm_points: FloatArray | None = None,
        known_boxes: Sequence[tuple[Sequence[float], Sequence[float]]] = (),
    ) -> ZoneVerdict:
        """`known_boxes`：[(min_xyz, max_xyz)] 已知物体 / 台面（排除）；`arm_points`：手臂连杆采样点（排除）。"""
        c = self.config
        p = np.asarray(points_world, float).reshape(-1, 3)
        if p.size == 0 or not len(tcps):
            return ZoneVerdict(1.0, math.inf, 0)
        keep = (p[:, 2] >= c.z_min_m) & (p[:, 2] <= c.z_max_m)
        inside = np.zeros(len(p), bool)
        for s in shoulders_xy:
            inside |= np.hypot(p[:, 0] - s[0], p[:, 1] - s[1]) <= c.radius_m
        keep &= inside
        for lo, hi in known_boxes:
            lo_a, hi_a = np.asarray(lo, float), np.asarray(hi, float)
            keep &= ~np.all((p >= lo_a) & (p <= hi_a), axis=1)
        q = p[keep]
        if arm_points is not None and len(q):
            a = np.asarray(arm_points, float).reshape(-1, 3)
            if len(a):
                d_self = np.min(np.linalg.norm(q[:, None, :] - a[None, :, :], axis=2), axis=1)
                q = q[d_self > c.self_radius_m]
        if len(q) < c.min_points:
            return ZoneVerdict(1.0, math.inf, int(len(q)))
        t = np.asarray(tcps, float).reshape(-1, 3)
        d = float(np.min(np.linalg.norm(q[:, None, :] - t[None, :, :], axis=2)))
        if d >= c.slow_m:
            scale = 1.0
        elif d < c.stop_m:
            scale = 0.0
        else:
            scale = c.min_scale + (1 - c.min_scale) * (d - c.stop_m) / (c.slow_m - c.stop_m)
        return ZoneVerdict(float(scale), d, int(len(q)))

    def update(self, *args: object, **kwargs: object) -> ZoneVerdict:
        v = self.evaluate(*args, **kwargs)  # type: ignore[arg-type]
        self.last = v
        if self.apply_scale is not None:
            # 倍率 0：手臂只能保持（安全链速度上限最小值），由调用方同时暂停手臂技能
            self.apply_scale(max(v.scale, 1e-3))
        return v
