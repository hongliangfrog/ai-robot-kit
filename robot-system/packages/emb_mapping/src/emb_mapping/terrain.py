"""地面风险检测（能力盘点 §不具备 5：门槛 > 1 cm、台阶、地毯边缘、楼梯口）。

激光雷达只扫一个水平面，看不到地面上的门槛，也看不到下楼的台阶口（"悬崖"）。
做法：头部 / 下视深度相机的点云投到地面，按栅格统计地面高度：

- **凸起**（门槛、电线、地毯边）：地面格高度 > `bump_m` 且 ≤ `max_step_m` → 可越过但要减速（`slow`）；
  > `max_step_m` → 不可通行（`block`，写进导航临时障碍层）；
- **悬崖**（台阶口、楼梯）：地面格低于 −`cliff_m`，或本应看到地面的格长期没有有效深度 → `block`；
- 输出 `TerrainReport`：危险格清单（地图坐标）、最近危险距离、建议速度倍率。

纯 numpy；地面高度以地图 z = 0 为基准（由相机外参 × 定位得到点云世界坐标）。
轮式底盘能越过的高度由硬件决定（默认 1.5 cm，BOM 中 100 mm 轮径的保守值）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from emb_core.geometry import Transform
from emb_core.types import CameraFrame


@dataclass(frozen=True)
class TerrainConfig:
    cell_m: float = 0.05
    bump_m: float = 0.008  # 高于它算"不平"
    max_step_m: float = 0.015  # 底盘能越过的最大高度
    cliff_m: float = 0.03  # 低于地面这么多算"悬崖"
    max_range_m: float = 2.0
    min_points: int = 6  # 每格至少这么多点才判断
    slow_scale: float = 0.4  # 前方有可越过的凸起时的速度倍率
    ground_band_m: float = 0.12  # 只看地面附近 ±band 的点（桌面等高处点不参与）


@dataclass
class TerrainCell:
    x_m: float
    y_m: float
    kind: str  # bump / step / cliff
    height_m: float


@dataclass
class TerrainReport:
    cells: list[TerrainCell] = field(default_factory=list)
    nearest_block_m: float = math.inf
    nearest_bump_m: float = math.inf
    speed_scale: float = 1.0

    @property
    def blocked(self) -> list[TerrainCell]:
        return [c for c in self.cells if c.kind in ("step", "cliff")]


def _points(frame: CameraFrame, T: Transform, max_range: float) -> np.ndarray:
    if frame.depth_m is None or frame.intrinsics is None:
        return np.zeros((0, 3))
    k = frame.intrinsics
    d = np.asarray(frame.depth_m, float)
    h, w = d.shape
    vs, us = np.mgrid[0:h:2, 0:w:2]
    z = d[::2, ::2]
    ok = (z > 0.05) & (z < max_range)
    x = (us[ok] - k.cx) / k.fx * z[ok]
    y = (vs[ok] - k.cy) / k.fy * z[ok]
    pc = np.stack([x, y, z[ok]], axis=1)
    return np.asarray(T.apply(pc))


def analyze(
    frame: CameraFrame,
    T_world_cam: Transform,
    robot_xy: tuple[float, float],
    config: TerrainConfig | None = None,
    expected_floor_xy: np.ndarray | None = None,
) -> TerrainReport:
    """单帧分析。`expected_floor_xy`：(N, 2) 本应看到地面的格中心（相机视野内、地图空闲），用于悬崖的"无深度"判定。"""
    c = config or TerrainConfig()
    pw = _points(frame, T_world_cam, c.max_range_m)
    rep = TerrainReport()
    near = pw[np.abs(pw[:, 2]) < c.ground_band_m] if pw.size else pw
    cells: dict[tuple[int, int], list[float]] = {}
    for x, y, z in near:
        cells.setdefault((int(math.floor(x / c.cell_m)), int(math.floor(y / c.cell_m))), []).append(
            float(z)
        )
    seen: set[tuple[int, int]] = set()
    for (ix, iy), zs in cells.items():
        if len(zs) < c.min_points:
            continue
        seen.add((ix, iy))
        z_hi = float(np.percentile(zs, 90))
        z_lo = float(np.percentile(zs, 10))
        cx, cy = (ix + 0.5) * c.cell_m, (iy + 0.5) * c.cell_m
        kind = ""
        if z_lo < -c.cliff_m:
            kind, hz = "cliff", z_lo
        elif z_hi > c.max_step_m:
            kind, hz = "step", z_hi
        elif z_hi > c.bump_m:
            kind, hz = "bump", z_hi
        if kind:
            rep.cells.append(TerrainCell(cx, cy, kind, hz))
    if expected_floor_xy is not None and pw.size:
        for x, y in np.asarray(expected_floor_xy, float):
            key = (int(math.floor(x / c.cell_m)), int(math.floor(y / c.cell_m)))
            # 视野内、本应是地面却没有任何地面附近的点，且更低处有点 / 或完全无深度 → 疑似台阶口
            if key not in cells:
                rep.cells.append(
                    TerrainCell(
                        (key[0] + 0.5) * c.cell_m, (key[1] + 0.5) * c.cell_m, "cliff", float("nan")
                    )
                )
    rx, ry = robot_xy
    for t in rep.cells:
        dist = math.hypot(t.x_m - rx, t.y_m - ry)
        if t.kind == "bump":
            rep.nearest_bump_m = min(rep.nearest_bump_m, dist)
        else:
            rep.nearest_block_m = min(rep.nearest_block_m, dist)
    if rep.nearest_block_m < 0.5:
        rep.speed_scale = 0.0
    elif rep.nearest_bump_m < 0.8 or rep.nearest_block_m < 1.0:
        rep.speed_scale = c.slow_scale
    return rep


def as_scan(
    report: TerrainReport,
    pose_xyyaw: tuple[float, float, float],
    n_beams: int = 360,
    max_range_m: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """把不可通行格转成"虚拟激光"（机体系角度, 距离），可直接喂给 `ScanAwarePlanner.add_scan`。"""
    angles = np.linspace(-math.pi, math.pi, n_beams, endpoint=False)
    ranges = np.full(n_beams, np.inf)
    x0, y0, yaw = pose_xyyaw
    for t in report.blocked:
        a = math.atan2(t.y_m - y0, t.x_m - x0) - yaw
        a = (a + math.pi) % (2 * math.pi) - math.pi
        k = int(round((a + math.pi) / (2 * math.pi) * n_beams)) % n_beams
        r = math.hypot(t.x_m - x0, t.y_m - y0)
        if r < max_range_m:
            ranges[k] = min(ranges[k], r)
    return angles, ranges
