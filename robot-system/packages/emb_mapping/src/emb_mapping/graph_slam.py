"""图优化 2D 激光 SLAM（SLAM 方案 S7，Cartographer / SLAM Toolbox 的结构）。

    slam = GraphSlam()
    for odom, (angles, ranges) in stream:
        slam.add_scan(odom, angles, ranges)        # 前端：里程计初值 → 对上一关键帧 ICP → 关键帧 → 回环
    slam.optimize()                                 # 后端：位姿图（回环时自动触发）
    grid = slam.build_map()                         # 由优化后的关键帧位姿重建占据栅格

- 关键帧：移动 > `kf_dist_m` 或转角 > `kf_angle_rad` 才建（降低图规模）；
- 前端约束：当前扫描对**局部子图**（最近 `submap_size` 个关键帧的点云拼接）做 PL-ICP，比对单帧更稳；
  ICP 退化（长走廊）时退回里程计约束的信息矩阵（只信 ICP 的非退化方向）；
- 回环：扫描上下文检索 + ICP 验证（`loop_closure`）；加入后优化；优化后卡方外点回环被剔除并重新优化；
- 地图：`GridMapper.integrate` 按优化后位姿重放所有关键帧扫描；
- 序列化：`to_dict / from_dict`（位姿图 + 扫描），支持续建（长期建图）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.types import Pose2D
from emb_mapping.lidar import IcpConfig, icp_point_to_line, to_points, transform
from emb_mapping.loop_closure import LoopDetector, ScanContextConfig
from emb_mapping.pose_graph import PoseGraph


@dataclass(frozen=True)
class GraphSlamConfig:
    kf_dist_m: float = 0.25
    kf_angle_rad: float = 0.25
    submap_size: int = 8
    odom_info: tuple[float, float, float] = (50.0, 50.0, 200.0)
    loop_every: int = 1
    max_range_m: float = 8.0
    icp: IcpConfig = field(default_factory=IcpConfig)
    scan_context: ScanContextConfig = field(default_factory=ScanContextConfig)


@dataclass
class KeyFrame:
    id: int
    odom: Pose2D
    angles: np.ndarray
    ranges: np.ndarray
    points: np.ndarray


class GraphSlam:
    def __init__(
        self, config: GraphSlamConfig | None = None, initial_pose: Pose2D | None = None
    ) -> None:
        self.config = config or GraphSlamConfig()
        self.graph = PoseGraph()
        self.loops = LoopDetector(self.config.scan_context)
        self.kfs: list[KeyFrame] = []
        self.initial = initial_pose or Pose2D(0.0, 0.0, 0.0)
        self.loop_edges = 0
        self.degenerate_frames = 0
        self._last_odom: Pose2D | None = None

    def pose(self, kid: int | None = None) -> Pose2D:
        if not self.kfs:
            return self.initial
        return self.graph.pose(self.kfs[-1].id if kid is None else kid)

    def _submap(self) -> np.ndarray:
        ks = self.kfs[-self.config.submap_size :]
        return np.vstack([transform(k.points, self.graph.pose(k.id)) for k in ks])

    def add_scan(self, odom: Pose2D, angles: np.ndarray, ranges: np.ndarray) -> bool:
        """返回是否新建了关键帧。"""
        c = self.config
        pts = to_points(angles, ranges, c.max_range_m)
        if not self.kfs:
            kf = KeyFrame(0, odom, np.asarray(angles), np.asarray(ranges), pts)
            self.kfs.append(kf)
            self.graph.add_node(0, self.initial, fixed=True)
            self.loops.add(pts)
            self._last_odom = odom
            return True
        last = self.kfs[-1]
        d_odom = last.odom.inverse().compose(odom)
        if (
            math.hypot(d_odom.x_m, d_odom.y_m) < c.kf_dist_m
            and abs(d_odom.yaw_rad) < c.kf_angle_rad
        ):
            return False
        guess = self.graph.pose(last.id).compose(d_odom)
        res = icp_point_to_line(pts, self._submap(), guess, c.icp)
        info_odom = np.diag(c.odom_info)
        if res.converged:
            new_pose = res.pose
            info = res.constrained_info() + (info_odom if res.degenerate else 0.0)
            if res.degenerate:
                self.degenerate_frames += 1
                new_pose = guess if res.rmse_m > 0.05 else res.pose
        else:
            new_pose, info = guess, info_odom
        kid = len(self.kfs)
        self.graph.add_node(kid, new_pose)
        rel = self.graph.pose(last.id).inverse().compose(new_pose)
        self.graph.add_edge(last.id, kid, rel, info, "odom")
        self.kfs.append(KeyFrame(kid, odom, np.asarray(angles), np.asarray(ranges), pts))
        self.loops.add(pts)
        if kid % c.loop_every == 0:
            cand = self.loops.detect(kid)
            if cand is not None:
                # cand.relative：query（当前帧）在 match 坐标系中的位姿 → 边 match → query
                self.graph.add_edge(
                    cand.match,
                    kid,
                    cand.relative,
                    np.diag([200.0, 200.0, 800.0]) * (0.02 / max(cand.rmse_m, 0.005)),
                    "loop",
                )
                self.loop_edges += 1
                self.optimize()
        self._last_odom = odom
        return True

    def optimize(self) -> Any:
        rep = self.graph.optimize(30)
        bad = self.graph.outliers()
        if bad:
            for e in bad:
                e.active = False
            rep = self.graph.optimize(30)
        return rep

    def build_map(self, resolution_m: float = 0.05, margin_m: float = 1.0) -> Any:
        from emb_mapping.grid_mapper import GridMapper, MapperConfig

        xy = np.array([[self.graph.pose(k.id).x_m, self.graph.pose(k.id).y_m] for k in self.kfs])
        r = self.config.max_range_m + margin_m
        bounds = (
            float(xy[:, 0].min() - r),
            float(xy[:, 1].min() - r),
            float(xy[:, 0].max() + r),
            float(xy[:, 1].max() + r),
        )
        m = GridMapper(MapperConfig(bounds_xy_m=bounds, resolution_m=resolution_m))
        for k in self.kfs:
            m.integrate(self.graph.pose(k.id), k.angles, k.ranges)
        return m.crop(0.3)

    def trajectory(self) -> list[Pose2D]:
        return [self.graph.pose(k.id) for k in self.kfs]

    def to_dict(self) -> dict[str, Any]:
        return {
            "keyframes": [
                {
                    "id": k.id,
                    "odom": [k.odom.x_m, k.odom.y_m, k.odom.yaw_rad],
                    "pose": list(self.graph.nodes[k.id]),
                    "angles": k.angles.tolist(),
                    "ranges": [r if math.isfinite(r) else None for r in k.ranges.tolist()],
                }
                for k in self.kfs
            ],
            "edges": [
                {
                    "i": e.i,
                    "j": e.j,
                    "z": [e.z.x_m, e.z.y_m, e.z.yaw_rad],
                    "info": e.info.tolist(),
                    "kind": e.kind,
                    "active": e.active,
                }
                for e in self.graph.edges
            ],
        }

    @staticmethod
    def from_dict(d: dict[str, Any], config: GraphSlamConfig | None = None) -> GraphSlam:
        s = GraphSlam(config)
        for k in d["keyframes"]:
            ranges = np.array([np.inf if r is None else r for r in k["ranges"]], float)
            angles = np.asarray(k["angles"], float)
            kf = KeyFrame(
                int(k["id"]),
                Pose2D(*k["odom"]),
                angles,
                ranges,
                to_points(angles, ranges, s.config.max_range_m),
            )
            s.kfs.append(kf)
            s.graph.add_node(kf.id, Pose2D(*k["pose"]), fixed=kf.id == 0)
            s.loops.add(kf.points)
        for e in d["edges"]:
            ed = s.graph.add_edge(
                int(e["i"]), int(e["j"]), Pose2D(*e["z"]), np.asarray(e["info"]), str(e["kind"])
            )
            ed.active = bool(e.get("active", True))
        return s
