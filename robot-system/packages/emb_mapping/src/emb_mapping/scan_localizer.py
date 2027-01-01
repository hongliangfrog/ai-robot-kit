"""激光地图定位（ADR-0021）：里程计预测 + 扫描与占据栅格的似然场匹配校正。

与 AMCL / Cartographer 纯定位模式同一类方法，这里用确定性的相关性扫描匹配（CSM）：

- **似然场**：地图障碍的距离场 d(x)，每束激光端点得分 exp(-d² / 2σ²)（对家具小位移、噪声稳健）；
- **预测**：`T_map_odom` 保持不变时，位姿 = T_map_odom ⊕ 里程计；
- **校正**：以预测位姿为中心，在 (x, y, yaw) 小窗口内多分辨率网格搜索使总分最大的位姿；
  分数高于阈值且与预测差异在门限内才接受，更新 T_map_odom（相当于把里程计漂移"吸收"掉）；
- **重定位**：`relocalize()` 在较大窗口（或全局候选点）内搜索，用于开机、被搬动、跟丢。

实现 `emb_core.interfaces.Localizer`（`latest()` / `relocalize()`）；另提供 `pose2d()` 供导航使用。
真机上可替换为 AMCL / slam_toolbox 定位模式 / RTAB-Map，接口不变。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.interfaces import PoseEstimate, TrackingState
from emb_core.types import Pose2D, wrap_angle_rad
from emb_mapping.localizers import pose2d_to_matrix
from emb_mapping.occupancy import OccupancyGrid


@dataclass(frozen=True)
class ScanLocalizerConfig:
    sigma_m: float = 0.10
    max_range_m: float = 5.0
    beam_stride: int = 1
    # 局部校正窗口与步长（粗 → 细两级）
    window_xy_m: float = 0.15
    window_yaw_rad: float = 0.12
    coarse_xy_m: float = 0.02
    coarse_yaw_rad: float = 0.01
    fine_xy_m: float = 0.01
    fine_yaw_rad: float = 0.005
    min_score: float = 0.55  # 平均每束得分阈值（0~1）
    max_correction_m: float = 0.25
    update_distance_m: float = 0.05  # 里程计移动超过它才做一次校正（节省算力）
    update_angle_rad: float = 0.05
    smoothing: float = 1.0  # 校正量的采纳比例（< 1 时低通）
    # 重定位
    relocalize_window_xy_m: float = 1.0
    relocalize_window_yaw_rad: float = math.pi


class LikelihoodField:
    """地图 → 端点似然查表（O(1) 查询）。"""

    def __init__(self, grid: OccupancyGrid, sigma_m: float) -> None:
        self.grid = grid
        d = grid.distance_field_m()
        self.table = np.exp(-(d**2) / (2.0 * sigma_m * sigma_m))

    def score(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        g = self.grid
        ix = np.floor((xs - g.origin_xy_m[0]) / g.resolution_m).astype(np.int64)
        iy = np.floor((ys - g.origin_xy_m[1]) / g.resolution_m).astype(np.int64)
        h, w = g.shape
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        out = np.zeros(xs.shape)
        out[ok] = self.table[iy[ok], ix[ok]]
        return out


class ScanMatchLocalizer:
    """激光扫描匹配定位器。

    `odom()` 返回里程计位姿（odom 系）；`scan()` 返回 (angles, ranges)（机体系，雷达装在机体中心）。
    """

    def __init__(
        self,
        grid: OccupancyGrid,
        odom: Callable[[], Pose2D],
        scan: Callable[[], tuple[np.ndarray, np.ndarray]],
        clock_now: Callable[[], float],
        config: ScanLocalizerConfig | None = None,
        initial_map_pose: Pose2D | None = None,
    ) -> None:
        self.config = config or ScanLocalizerConfig()
        self.field = LikelihoodField(grid, self.config.sigma_m)
        self._odom = odom
        self._scan = scan
        self._now = clock_now
        self._T_map_odom = Pose2D(0.0, 0.0, 0.0)
        self._last_update_odom: Pose2D | None = None
        self._last_score = 0.0
        self._state = TrackingState.INITIALIZING
        self.corrections: list[tuple[float, float, float]] = []  # 每次校正的 (dx, dy, dyaw)
        self.rejections = 0
        if initial_map_pose is not None:
            self.set_pose(initial_map_pose)

    # ---------------------------------------------------------------- 状态

    def set_pose(self, map_pose: Pose2D) -> None:
        """给定当前时刻在地图中的位姿（初始化 / 人工设定），重算 T_map_odom。"""
        o = self._odom()
        self._T_map_odom = map_pose.compose(o.inverse())
        self._last_update_odom = None
        self._state = TrackingState.TRACKING

    @property
    def last_score(self) -> float:
        return self._last_score

    def predicted(self) -> Pose2D:
        return self._T_map_odom.compose(self._odom())

    # ---------------------------------------------------------------- 匹配

    def _endpoints(self) -> tuple[np.ndarray, np.ndarray]:
        c = self.config
        angles, ranges = self._scan()
        a = np.asarray(angles)[:: c.beam_stride]
        r = np.asarray(ranges)[:: c.beam_stride]
        ok = np.isfinite(r) & (r > 0.05) & (r < c.max_range_m)
        return a[ok], r[ok]

    def _score_grid(
        self,
        a: np.ndarray,
        r: np.ndarray,
        center: Pose2D,
        wxy: float,
        wyaw: float,
        sxy: float,
        syaw: float,
    ) -> tuple[float, Pose2D]:
        xs = np.arange(-wxy, wxy + 1e-9, sxy)
        yaws = np.arange(-wyaw, wyaw + 1e-9, syaw)
        best, best_pose = -1.0, center
        for dyaw in yaws:
            th = center.yaw_rad + dyaw
            ex = r * np.cos(a + th)  # 端点相对机体中心的世界系偏移
            ey = r * np.sin(a + th)
            # 所有平移候选一次算：(nx, ny, beams)
            n = xs.size
            X = np.broadcast_to(center.x_m + xs[:, None, None] + ex[None, None, :], (n, n, ex.size))
            Y = np.broadcast_to(center.y_m + xs[None, :, None] + ey[None, None, :], (n, n, ex.size))
            s = self.field.score(X, Y).mean(axis=2)
            i, j = np.unravel_index(int(np.argmax(s)), s.shape)
            if s[i, j] > best:
                best = float(s[i, j])
                best_pose = Pose2D(center.x_m + xs[i], center.y_m + xs[j], th)
        return best, best_pose

    def match(
        self, center: Pose2D, window_xy_m: float, window_yaw_rad: float
    ) -> tuple[float, Pose2D]:
        """以 center 为中心搜索最优位姿（粗 → 细）。返回（平均得分，位姿）。"""
        c = self.config
        a, r = self._endpoints()
        if a.size < 10:
            return 0.0, center
        s0, p0 = self._score_grid(
            a,
            r,
            center,
            window_xy_m,
            window_yaw_rad,
            max(c.coarse_xy_m, window_xy_m / 12),
            max(c.coarse_yaw_rad, window_yaw_rad / 24),
        )
        s1, p1 = self._score_grid(
            a, r, p0, 2 * c.coarse_xy_m, 2 * c.coarse_yaw_rad, c.fine_xy_m, c.fine_yaw_rad
        )
        return (s1, p1) if s1 >= s0 else (s0, p0)

    def update(self, force: bool = False) -> Pose2D:
        """里程计移动足够时做一次局部校正；返回当前地图位姿。"""
        c = self.config
        o = self._odom()
        if not force and self._last_update_odom is not None:
            d = self._last_update_odom.inverse().compose(o)
            if (
                math.hypot(d.x_m, d.y_m) < c.update_distance_m
                and abs(d.yaw_rad) < c.update_angle_rad
            ):
                return self._T_map_odom.compose(o)
        pred = self._T_map_odom.compose(o)
        score, best = self.match(pred, c.window_xy_m, c.window_yaw_rad)
        self._last_score = score
        self._last_update_odom = o
        dx, dy = best.x_m - pred.x_m, best.y_m - pred.y_m
        dyaw = wrap_angle_rad(best.yaw_rad - pred.yaw_rad)
        if score >= c.min_score and math.hypot(dx, dy) <= c.max_correction_m:
            k = c.smoothing
            corrected = Pose2D(pred.x_m + k * dx, pred.y_m + k * dy, pred.yaw_rad + k * dyaw)
            self._T_map_odom = corrected.compose(o.inverse())
            self.corrections.append((dx, dy, dyaw))
            self._state = TrackingState.TRACKING
            return corrected
        self.rejections += 1
        if score < 0.5 * c.min_score:
            self._state = TrackingState.LOST
        return pred

    def pose2d(self) -> Pose2D:
        """导航用：地图系位姿（带局部校正）。"""
        return self.update()

    # ---------------------------------------------------------------- Localizer 接口

    def latest(self) -> PoseEstimate | None:
        p = self.predicted()
        return PoseEstimate(self._now(), pose2d_to_matrix(p.x_m, p.y_m, p.yaw_rad), self._state)

    def relocalize(self, candidates: Sequence[Pose2D] | None = None) -> bool:
        """大窗口搜索（可给候选位姿，如各命名地点），得分达标则接受。"""
        c = self.config
        centers = list(candidates) if candidates else [self.predicted()]
        best_s, best_p = -1.0, centers[0]
        for ctr in centers:
            s, p = self.match(ctr, c.relocalize_window_xy_m, c.relocalize_window_yaw_rad)
            if s > best_s:
                best_s, best_p = s, p
        # 细化
        s, p = self.match(best_p, 3 * c.coarse_xy_m, 3 * c.coarse_yaw_rad)
        if s >= best_s:
            best_s, best_p = s, p
        self._last_score = best_s
        if best_s >= c.min_score:
            self.set_pose(best_p)
            return True
        self._state = TrackingState.LOST
        return False
