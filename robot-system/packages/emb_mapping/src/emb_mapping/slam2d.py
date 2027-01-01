"""2D 激光 SLAM 会话（SLAM 方案 S5 / S8）：前端（ICP 扫描到子图）+ 关键帧 + 回环 + 位姿图 + 地图重建。

    s = SlamSession()
    for stamp, odom_xyt, angles, ranges in log:
        s.add_scan(stamp, odom_xyt, angles, ranges)      # 可选 IMU：s.add_imu(...)（预积分给航向先验）
    s.finish()                                           # 最后一次全局优化
    grid = s.rebuild_map(bounds, 0.05)

- 预测：里程计增量（有 IMU 时航向用 IMU 预积分替换，轮子打滑时更可靠）；
- 前端：当前扫描对局部子图（最近 `submap_frames` 个关键帧点云，在当前估计系下合并）做 ICP；
  ICP 失败（内点少）时退回里程计预测，协方差放大；
- 关键帧：移动 ≥ `kf_dist_m` 或转动 ≥ `kf_angle_rad` 或超过 `kf_time_s`；
- 每个关键帧一条里程计边（信息矩阵 = ICP 协方差的逆）；回环检测命中 → 回环边 → 立即优化 + 剔除错误回环；
- `map_sharpness(grid)`：地图清晰度（占据格占比越低、墙越"薄"越好），回环前后对比用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from emb_mapping.icp import IcpConfig, icp, scan_to_points, se2
from emb_mapping.imu import PlanarPreintegrator
from emb_mapping.loop_closure import LoopConfig, LoopDetector
from emb_mapping.occupancy import OccupancyGrid
from emb_mapping.pose_graph import PoseGraph, relative, wrap


@dataclass(frozen=True)
class SlamConfig:
    kf_dist_m: float = 0.25
    kf_angle_rad: float = 0.2
    kf_time_s: float = 5.0
    submap_frames: int = 10
    max_range_m: float = 8.0
    voxel_m: float = 0.03
    min_icp_inliers: float = 0.5
    odom_info: tuple[float, float, float] = (100.0, 100.0, 400.0)  # ICP 失败时的里程计边信息
    loop: LoopConfig = field(default_factory=LoopConfig)
    optimize_every_loop: bool = True


def voxel_downsample(p: np.ndarray, voxel: float) -> np.ndarray:
    if len(p) == 0:
        return p
    keys = np.floor(p / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return p[np.sort(idx)]


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a ⊕ b（b 在 a 系下）。"""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def transform_points(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    c, s = math.cos(x[2]), math.sin(x[2])
    return p @ np.array([[c, s], [-s, c]]) + x[:2]


@dataclass
class Keyframe:
    stamp_s: float
    points: np.ndarray  # 机体系
    odom: np.ndarray  # 该帧的里程计读数（x, y, θ）


class SlamSession:
    def __init__(self, config: SlamConfig | None = None) -> None:
        self.c = config or SlamConfig()
        self.graph = PoseGraph()
        self.kfs: list[Keyframe] = []
        self.loops = LoopDetector(self.c.loop)
        self.pose = np.zeros(3)  # 当前估计（地图系）
        self._last_odom: np.ndarray | None = None
        self._last_kf_odom: np.ndarray | None = None
        self._last_kf_t = -1e9
        self.imu = PlanarPreintegrator()
        self._imu_used = False
        self.loop_edges = 0
        self.rejected_loops = 0
        self.icp_failures = 0

    # ------------------------------------------------------------ 输入

    def add_imu(self, gyro_z: float, acc_xy: np.ndarray, dt: float) -> None:
        self.imu.integrate(gyro_z, acc_xy, dt)
        self._imu_used = True

    def _submap(self) -> np.ndarray:
        pts = [
            transform_points(k.points, self.graph.nodes[i])
            for i, k in list(enumerate(self.kfs))[-self.c.submap_frames :]
        ]
        return voxel_downsample(np.concatenate(pts), self.c.voxel_m) if pts else np.zeros((0, 2))

    def add_scan(
        self, stamp_s: float, odom_xyt: np.ndarray, angles: np.ndarray, ranges: np.ndarray
    ) -> bool:
        """返回是否新建了关键帧。"""
        odom = np.asarray(odom_xyt, float)
        pts = voxel_downsample(scan_to_points(angles, ranges, self.c.max_range_m), self.c.voxel_m)
        if self._last_odom is None:
            self._last_odom = odom
        delta = relative(self._last_odom, odom)
        if self._imu_used and self.imu.dt_total > 0:
            delta[2] = self.imu.dtheta  # IMU 航向更可靠（打滑时轮速航向会错）
        pred = compose(self.pose, delta)
        self._last_odom = odom
        self.imu.reset()
        self._imu_used = False
        if not self.kfs:
            self.pose = pred
            self._new_kf(stamp_s, pts, odom, None, None)
            return True
        sub = self._submap()
        r = icp(pts, sub, se2(*pred), IcpConfig())
        if r.converged and r.inlier_ratio >= self.c.min_icp_inliers:
            self.pose = np.array(r.xyt)
            cov = r.cov
        else:
            self.icp_failures += 1
            self.pose = pred
            cov = None
        ko = self._last_kf_odom
        moved = relative(ko, odom) if ko is not None else np.zeros(3)
        if (
            math.hypot(moved[0], moved[1]) >= self.c.kf_dist_m
            or abs(moved[2]) >= self.c.kf_angle_rad
            or stamp_s - self._last_kf_t >= self.c.kf_time_s
        ):
            self._new_kf(stamp_s, pts, odom, relative(self.graph.nodes[-1], self.pose), cov)
            return True
        return False

    def _new_kf(
        self,
        stamp_s: float,
        pts: np.ndarray,
        odom: np.ndarray,
        z: np.ndarray | None,
        cov: np.ndarray | None,
    ) -> None:
        k = self.graph.add_node(self.pose)
        self.kfs.append(Keyframe(stamp_s, pts, odom))
        self._last_kf_odom, self._last_kf_t = odom, stamp_s
        if z is not None:
            info = (
                np.diag(self.c.odom_info) if cov is None else np.linalg.inv(cov + np.eye(3) * 1e-6)
            )
            self.graph.add_edge(k - 1, k, z, info, "odom")
        q = self.loops.add(pts)
        cand = self.loops.detect(q, self.graph.nodes)
        if cand is not None and cand.accepted and cand.result is not None:
            zx = np.array(cand.result.xyt)
            info = np.linalg.inv(cand.result.cov + np.eye(3) * 1e-6)
            self.graph.add_edge(cand.match, q, zx, info, "loop")
            self.loop_edges += 1
            if self.c.optimize_every_loop:
                self.optimize()

    def optimize(self) -> list[float]:
        hist = self.graph.optimize(robust="cauchy", delta=2.0)
        bad = self.graph.prune_outliers()
        if bad:
            self.rejected_loops += len(bad)
            hist += self.graph.optimize(robust="cauchy", delta=2.0)
        self.pose = self.graph.nodes[-1].copy()
        return hist

    def finish(self) -> list[float]:
        return self.optimize() if self.graph.edges else []

    # ------------------------------------------------------------ 输出

    def trajectory(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array([k.stamp_s for k in self.kfs]), np.array(self.graph.nodes)

    def rebuild_map(
        self,
        bounds_xy_m: tuple[float, float, float, float],
        resolution_m: float = 0.05,
        min_hits: int = 2,
    ) -> OccupancyGrid:
        g = OccupancyGrid.empty(bounds_xy_m, resolution_m)
        hits = np.zeros_like(g.grid, dtype=np.int32)
        for k, x in zip(self.kfs, self.graph.nodes):
            p = transform_points(k.points, x)
            for px, py in p:
                ix, iy = g.world_to_cell(float(px), float(py))
                if g.in_bounds(ix, iy):
                    hits[iy, ix] += 1
        g.grid[hits >= min_hits] = 1
        return g


def map_sharpness(grid: OccupancyGrid) -> float:
    """占据格中"孤立 / 薄"的比例的反面：墙重影越少，相邻占据格越少 → 值越接近 1。"""
    g = np.asarray(grid.grid) > 0
    if not g.any():
        return 0.0
    nb = np.zeros(g.shape, int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                nb += np.roll(np.roll(g, dy, 0), dx, 1)
    thick = (nb[g] >= 5).mean()  # 周围 ≥ 5 个占据邻居 = 墙被"画厚"（重影）
    return float(1.0 - thick)
