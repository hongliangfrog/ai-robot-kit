"""产业级清单 1.3 / 1.4 / 1.5（docs/history/industrial-todo.md）：点云几何、体素地图、代价地图、路径平滑、物体跟踪、6D 位姿。"""

from __future__ import annotations

import math
import unittest

import numpy as np


def _box_points(size: tuple[float, float, float], n: int = 1500, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sx, sy, sz = size
    faces = []
    for _ in range(n):
        f = rng.integers(0, 6)
        p = rng.uniform(-0.5, 0.5, 3) * size
        ax = f // 2
        p[ax] = (0.5 if f % 2 else -0.5) * size[ax]
        faces.append(p)
    return np.asarray(faces)


class Geometry3dTest(unittest.TestCase):
    def test_plane_clusters_obb(self) -> None:
        from emb_mapping.geometry3d import euclidean_clusters, obb, ransac_plane, voxel_downsample

        rng = np.random.default_rng(0)
        table = np.column_stack(
            [rng.uniform(0, 1, 2000), rng.uniform(0, 1, 2000), 0.75 + rng.normal(0, 0.002, 2000)]
        )
        a = _box_points((0.06, 0.04, 0.1), 300) + [0.3, 0.3, 0.8]
        b = _box_points((0.05, 0.05, 0.05), 300) + [0.7, 0.6, 0.78]
        P = np.vstack([table, a, b])
        n, d, inl = ransac_plane(P, 0.006, normal_hint=np.array([0, 0, 1.0]))
        self.assertGreater(abs(n[2]), 0.99)
        self.assertAlmostEqual(-d / n[2], 0.75, delta=0.005)
        rest = P[~inl & (P[:, 2] > 0.755)]
        cl = euclidean_clusters(rest, 0.02, 30)
        self.assertEqual(len(cl), 2)
        o = obb(a)
        self.assertAlmostEqual(float(o.half[0]) * 2, 0.1, delta=0.01)
        # 1 m × 1 m 桌面按 5 cm 体素最多 20 × 20 = 400 格（桌面厚度 ±2 mm，可能跨 z 边界 ×2），
        # 两个盒子 < 30 格：上界 ≈ 830；旧断言 len(P)/5 = 520 小于这个几何下限，是错的
        ds = voxel_downsample(P, 0.05)
        self.assertLessEqual(len(ds), 2 * 400 + 40)
        self.assertLess(len(ds), len(P) / 3)
        # 每个非空体素恰好输出一个点（输出是格内质心，质心本身可能落在相邻格，所以按输入点的格数核对）
        self.assertEqual(len(np.unique(np.floor(P / 0.05).astype(int), axis=0)), len(ds))


class VoxelCostmapTest(unittest.TestCase):
    def test_voxel_height_projection(self) -> None:
        from emb_mapping.voxel import VoxelMap

        vm = VoxelMap(0.05)
        tabletop = np.array(
            [[x, y, 0.75] for x in np.arange(1.0, 1.5, 0.02) for y in np.arange(0.0, 0.5, 0.02)]
        )
        for _ in range(3):
            vm.insert(tabletop, (0.0, 0.25, 1.2))
        g = vm.to_occupancy([0, -1, 3, 2], z_min=0.05, z_max=1.4)
        self.assertFalse(g.is_free(1.2, 0.2))  # 桌面（悬空）在 2D 激光平面上看不到，体素地图看得到
        g2 = vm.to_occupancy([0, -1, 3, 2], z_min=0.05, z_max=0.5)
        self.assertTrue(g2.is_free(1.2, 0.2))  # 只关心 0.5 m 以下：桌面不算（机器人矮时能钻过去）

    def test_layers_and_inflation(self) -> None:
        from emb_mapping.costmap import (
            INSCRIBED,
            LETHAL,
            InflationLayer,
            LayeredCostmap,
            ObstacleLayer,
            SocialLayer,
            StaticLayer,
        )
        from emb_mapping.occupancy import Box2D, OccupancyGrid

        # 障碍：x 2.0~2.2，y −0.1~0.1（Box2D 为中心 + 半尺寸）
        static = OccupancyGrid.from_boxes([Box2D(2.1, 0.0, 0.1, 0.1)], [0, -2, 4, 2], 0.05)
        obs = ObstacleLayer()
        obs.add_scan(static, (0.0, 0.0, 0.0), np.array([math.pi / 2]), np.array([1.0]), now=0.0)
        soc = SocialLayer([(1.0, -1.0, 0.5, 0.0)])
        cm = LayeredCostmap(static, [StaticLayer(static), obs, soc, InflationLayer(0.27, 0.6)])
        cm.update()
        self.assertEqual(cm.cost(2.1, 0.0), LETHAL)
        self.assertEqual(cm.cost(0.0, 1.0), LETHAL)  # 激光障碍
        self.assertEqual(cm.cost(1.9, 0.0), INSCRIBED)  # 膨胀内切圆
        self.assertGreater(
            cm.cost(1.4, -1.0), cm.cost(0.6, -1.0)
        )  # 社交：人前方（运动方向）代价更高
        obs.now = 10.0  # 衰减后障碍消失
        cm.update()
        self.assertLess(cm.cost(0.0, 1.0), LETHAL)
        self.assertFalse(cm.as_occupancy().is_free(2.1, 0.0))


class PathSmoothingTest(unittest.TestCase):
    def test_smoother_reduces_curvature_and_stays_free(self) -> None:
        from emb_mapping.occupancy import Box2D, OccupancyGrid
        from emb_mapping.path_smoothing import curvature, resample, smooth

        # 障碍：x 1.4~1.6，y 0.3~1.0（Box2D 为中心 + 半尺寸）
        g = OccupancyGrid.from_boxes([Box2D(1.5, 0.65, 0.1, 0.35)], [0, -1, 3, 2], 0.05)
        df = g.distance_field_m()

        def dist(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
            ix = np.clip(((xs - g.origin_xy_m[0]) / g.resolution_m).astype(int), 0, df.shape[1] - 1)
            iy = np.clip(((ys - g.origin_xy_m[1]) / g.resolution_m).astype(int), 0, df.shape[0] - 1)
            return df[iy, ix]

        zig = resample(
            [[0, 0], [0.5, 0.05], [1.0, -0.05], [1.5, 0.05], [2.0, -0.05], [2.5, 0.0]], 0.05
        )
        sm = smooth(zig, dist, robot_radius=0.1, iterations=300)
        self.assertLess(float(curvature(sm).max()), float(curvature(zig).max()))
        self.assertTrue(np.all(dist(sm[:, 0], sm[:, 1]) > 0.1))
        self.assertTrue(np.allclose(sm[0], zig[0]) and np.allclose(sm[-1], zig[-1]))


class TrackingPoseTest(unittest.TestCase):
    def test_tracker_keeps_ids_through_occlusion(self) -> None:
        from emb_mapping.object_tracker import Detection3D, ObjectTracker

        tr = ObjectTracker(confirm_hits=2, max_missed=5)
        A, B = np.array([1.0, 0.0, 0.8]), np.array([1.2, 0.1, 0.8])
        for _ in range(3):
            tr.update([Detection3D(A, "cup"), Detection3D(B, "box")])
        ids = {t.label: t.id for t in tr.tracks}
        for _ in range(3):  # B 被挡住 3 帧
            tr.update(
                [Detection3D(A + 0.002, "cup")],
                occluded=lambda p: bool(np.linalg.norm(p - B) < 0.05),
            )
        tr.update([Detection3D(A, "cup"), Detection3D(B + 0.005, "box")])
        self.assertEqual({t.label: t.id for t in tr.tracks}, ids)  # id 不变
        tr.update([Detection3D(B, "box"), Detection3D(A, "cup")])  # 检测顺序打乱：仍正确关联
        self.assertEqual({t.label: t.id for t in tr.tracks}, ids)

    def test_pose_estimation_recovers_rotation(self) -> None:
        from emb_mapping.pose_estimation import estimate

        model = _box_points((0.12, 0.06, 0.03), 1200, 1)
        th = 0.6
        R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        t = np.array([0.5, 0.2, 0.8])
        scene = _box_points((0.12, 0.06, 0.03), 1200, 2) @ R.T + t
        est = estimate(model, scene, inlier_m=0.004)
        self.assertLess(float(np.linalg.norm(est.T[:3, 3] - t)), 0.01)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(est.T[:3, 0] @ R[:, 0]))))))
        self.assertLess(ang, 5.0)  # 长边朝向（盒子 180° 对称）
        self.assertGreater(est.confidence, 0.3)


if __name__ == "__main__":
    unittest.main()
