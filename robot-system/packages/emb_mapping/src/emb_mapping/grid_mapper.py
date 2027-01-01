"""2D 激光建图（ADR-0022）：里程计预测 + 扫描对"已建地图"匹配校正 + 对数几率占据栅格更新。

与 GMapping / Hector / slam_toolbox 同类的在线建图（这里是单假设、无回环的最小实现，适合单个房间 / 小户型；
大场景或需要回环时换 slam_toolbox，导出同样的 PGM + YAML 即可，下游不变）。

- 占据更新：每束激光沿射线把经过的栅格记为空闲（log-odds −l_free），端点记为占据（+l_occ），限幅防过度自信；
- 校正：把当前扫描与"已建地图"（当前 log-odds 阈值化 → 距离场 → 似然场）做局部网格搜索
  （复用 `ScanMatchLocalizer` 的匹配），得分达标才采纳，否则只用里程计；
- 关键帧：移动超过 `update_distance_m` / `update_angle_rad` 才处理一帧（控制算力与漂移累积）；
- 导出：`to_grid()` → `OccupancyGrid`（未知按占据），`save(yaml)` → ROS map_server 格式。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.types import Pose2D
from emb_mapping.occupancy import OccupancyGrid


@dataclass(frozen=True)
class MapperConfig:
    bounds_xy_m: tuple[float, float, float, float] = (-10.0, -10.0, 10.0, 10.0)
    resolution_m: float = 0.05
    l_occ: float = 0.85
    l_free: float = 0.4
    l_min: float = -4.0
    l_max: float = 4.0
    occ_threshold: float = 0.6  # 概率 > 0.6 视为占据
    free_threshold: float = 0.35  # 概率 < 0.35 视为空闲；中间为未知
    max_range_m: float = 6.0
    update_distance_m: float = 0.10
    update_angle_rad: float = 0.10
    match_min_scans: int = 3  # 前几帧地图太空，不做匹配
    match_window_xy_m: float = 0.15
    match_window_yaw_rad: float = 0.10
    match_min_score: float = 0.45


def bresenham(x0: int, y0: int, x1: int, y1: int) -> tuple[np.ndarray, np.ndarray]:
    """栅格射线（不含终点）。"""
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    err = dx + dy
    xs, ys = [], []
    x, y = x0, y0
    while (x, y) != (x1, y1):
        xs.append(x)
        ys.append(y)
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)


class GridMapper:
    """`initial_pose`：第一帧在地图中的位姿（默认原点；真机上常取充电桩位姿，让地图坐标与场所配置对齐）。"""

    def __init__(
        self, config: MapperConfig | None = None, initial_pose: Pose2D | None = None
    ) -> None:
        self.config = c = config or MapperConfig()
        x0, y0, x1, y1 = c.bounds_xy_m
        self._origin = (float(x0), float(y0))
        self._res = float(c.resolution_m)
        w = int(math.ceil((x1 - x0) / self._res))
        h = int(math.ceil((y1 - y0) / self._res))
        self.logodds = np.zeros((h, w), dtype=np.float32)
        self.pose = initial_pose or Pose2D(0.0, 0.0, 0.0)
        self._last_odom: Pose2D | None = None
        self._last_kf: Pose2D | None = None
        self.scans = 0
        self.corrections = 0
        self.trajectory: list[tuple[float, float, float]] = []

    # ---------------------------------------------------------------- 坐标

    def _cell(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.floor((x - self._origin[0]) / self._res).astype(np.int64),
            np.floor((y - self._origin[1]) / self._res).astype(np.int64),
        )

    # ---------------------------------------------------------------- 更新

    def integrate(self, pose: Pose2D, angles: np.ndarray, ranges: np.ndarray) -> None:
        """在给定位姿下把一帧扫描写进地图。"""
        c = self.config
        h, w = self.logodds.shape
        a = np.asarray(angles, dtype=np.float64) + pose.yaw_rad
        r = np.asarray(ranges, dtype=np.float64)
        hit = np.isfinite(r) & (r > 0.05) & (r < c.max_range_m)
        # 无回波的射线只清到最大量程（不标占据）
        reach = np.where(hit, r, np.where(np.isfinite(r), 0.0, c.max_range_m))
        ex = pose.x_m + reach * np.cos(a)
        ey = pose.y_m + reach * np.sin(a)
        cx, cy = self._cell(np.array([pose.x_m]), np.array([pose.y_m]))
        ix, iy = self._cell(ex, ey)
        for k in range(a.size):
            if reach[k] <= 0:
                continue
            fx, fy = bresenham(int(cx[0]), int(cy[0]), int(ix[k]), int(iy[k]))
            ok = (fx >= 0) & (fx < w) & (fy >= 0) & (fy < h)
            self.logodds[fy[ok], fx[ok]] -= c.l_free
        ok = hit & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        self.logodds[iy[ok], ix[ok]] += c.l_occ + c.l_free  # 端点：抵消本帧可能的空闲扣分再加占据
        np.clip(self.logodds, c.l_min, c.l_max, out=self.logodds)

    def update(self, odom: Pose2D, angles: np.ndarray, ranges: np.ndarray) -> Pose2D:
        """一帧：里程计增量预测 → （地图足够时）扫描匹配校正 → 写入地图。返回地图系位姿。"""
        c = self.config
        if self._last_odom is None:
            self._last_odom = odom
            self.integrate(self.pose, angles, ranges)
            self._last_kf = self.pose
            self.scans += 1
            self.trajectory.append((self.pose.x_m, self.pose.y_m, self.pose.yaw_rad))
            return self.pose
        delta = self._last_odom.inverse().compose(odom)
        self._last_odom = odom
        self.pose = self.pose.compose(delta)
        assert self._last_kf is not None
        d = self._last_kf.inverse().compose(self.pose)
        if math.hypot(d.x_m, d.y_m) < c.update_distance_m and abs(d.yaw_rad) < c.update_angle_rad:
            return self.pose
        if self.scans >= c.match_min_scans:
            from emb_mapping.scan_localizer import ScanLocalizerConfig, ScanMatchLocalizer

            grid = self.to_grid(unknown_as_occupied=False)
            loc = ScanMatchLocalizer(
                grid,
                lambda: Pose2D(0.0, 0.0, 0.0),
                lambda: (np.asarray(angles), np.asarray(ranges)),
                lambda: 0.0,
                ScanLocalizerConfig(
                    sigma_m=0.08,
                    max_range_m=c.max_range_m,
                    window_xy_m=c.match_window_xy_m,
                    window_yaw_rad=c.match_window_yaw_rad,
                    min_score=c.match_min_score,
                    max_correction_m=2 * c.match_window_xy_m,
                ),
            )
            score, best = loc.match(self.pose, c.match_window_xy_m, c.match_window_yaw_rad)
            if score >= c.match_min_score:
                self.pose = best
                self.corrections += 1
        self.integrate(self.pose, angles, ranges)
        self._last_kf = self.pose
        self.scans += 1
        self.trajectory.append((self.pose.x_m, self.pose.y_m, self.pose.yaw_rad))
        return self.pose

    # ---------------------------------------------------------------- 导出

    def probability(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logodds))

    def to_grid(self, unknown_as_occupied: bool = True) -> OccupancyGrid:
        c = self.config
        p = self.probability()
        occ = p > c.occ_threshold
        if unknown_as_occupied:
            occ |= p >= c.free_threshold
        return OccupancyGrid(occ.astype(np.uint8), self._res, self._origin)

    def crop(self, margin_m: float = 0.5) -> OccupancyGrid:
        """裁掉从未观测到的边缘（保存前调用，地图文件更小）。"""
        g = self.to_grid()
        seen = np.abs(self.logodds) > 1e-3
        if not seen.any():
            return g
        ys, xs = np.nonzero(seen)
        m = int(math.ceil(margin_m / self._res))
        y0, y1 = max(0, ys.min() - m), min(seen.shape[0], ys.max() + m + 1)
        x0, x1 = max(0, xs.min() - m), min(seen.shape[1], xs.max() + m + 1)
        return OccupancyGrid(
            g.grid[y0:y1, x0:x1],
            self._res,
            (self._origin[0] + x0 * self._res, self._origin[1] + y0 * self._res),
        )

    def save(self, yaml_path: str, margin_m: float = 0.5) -> OccupancyGrid:
        g = self.crop(margin_m)
        g.save_pgm(yaml_path)
        return g


def build_map_from_log(
    frames: Sequence[tuple[Pose2D, np.ndarray, np.ndarray]],
    config: MapperConfig | None = None,
    progress: Callable[[int, Pose2D], None] | None = None,
    initial_pose: Pose2D | None = None,
) -> GridMapper:
    """离线建图：(里程计, angles, ranges) 序列 → 地图（真机上先录一遍再建图，便于调参重放）。"""
    m = GridMapper(config, initial_pose)
    for i, (odom, a, r) in enumerate(frames):
        p = m.update(odom, a, r)
        if progress is not None:
            progress(i, p)
    return m
