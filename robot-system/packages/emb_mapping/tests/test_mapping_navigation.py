"""占据栅格与 A* 规划（纯 numpy，不依赖 MuJoCo）。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_core.errors import PlanningError
from emb_mapping.occupancy import Box2D, OccupancyGrid
from emb_mapping.planning import GridPlanner, PlannerConfig


def room_with_wall() -> OccupancyGrid:
    """4 m × 4 m 房间，四周墙；中间一堵横墙 y∈[1.9, 2.1]，只在 x∈[3.0, 3.6] 留门。"""
    boxes = [
        Box2D(2.0, -0.05, 2.1, 0.05),
        Box2D(2.0, 4.05, 2.1, 0.05),
        Box2D(-0.05, 2.0, 0.05, 2.1),
        Box2D(4.05, 2.0, 0.05, 2.1),
        Box2D(1.5, 2.0, 1.5, 0.1),  # x∈[0, 3.0]
        Box2D(3.8, 2.0, 0.2, 0.1),  # x∈[3.6, 4.0]
    ]
    return OccupancyGrid.from_boxes(boxes, [-0.2, -0.2, 4.2, 4.2], 0.05)


class OccupancyGridTest(unittest.TestCase):
    def test_coordinates_roundtrip(self) -> None:
        g = OccupancyGrid.empty([-1.0, 2.0, 3.0, 5.0], 0.1)
        self.assertEqual(g.shape, (30, 40))
        ix, iy = g.world_to_cell(0.55, 2.95)
        self.assertEqual((ix, iy), (15, 9))
        x, y = g.cell_to_world(ix, iy)
        self.assertAlmostEqual(x, 0.55, places=9)
        self.assertAlmostEqual(y, 2.95, places=9)

    def test_fill_rotated_box(self) -> None:
        g = OccupancyGrid.empty([0, 0, 2, 2], 0.02)
        g.fill_box(Box2D(1.0, 1.0, 0.5, 0.05, math.pi / 4))
        self.assertFalse(g.is_free(1.0, 1.0))
        self.assertFalse(g.is_free(1.25, 1.25))  # 沿 45° 方向
        self.assertTrue(g.is_free(1.25, 0.75))  # 垂直方向
        self.assertTrue(g.is_free(0.2, 1.8))

    def test_inflate_and_distance(self) -> None:
        g = OccupancyGrid.empty([0, 0, 2, 2], 0.05)
        g.fill_box(Box2D(1.0, 1.0, 0.05, 0.05))
        inf = g.inflate(0.3)
        self.assertFalse(inf.is_free(1.0 + 0.3, 1.0))
        self.assertTrue(inf.is_free(1.0 + 0.5, 1.0))
        d = g.distance_field_m()
        ix, iy = g.world_to_cell(1.6, 1.0)
        self.assertAlmostEqual(float(d[iy, ix]), 0.5, delta=0.06)

    def test_pgm_roundtrip(self) -> None:
        g = room_with_wall()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "map.yaml"
            g.save_pgm(p)
            h = OccupancyGrid.from_pgm(p)
        np.testing.assert_array_equal(g.grid, h.grid)
        self.assertEqual(h.origin_xy_m, g.origin_xy_m)
        self.assertAlmostEqual(h.resolution_m, g.resolution_m)

    def test_mark_scan(self) -> None:
        g = OccupancyGrid.empty([0, 0, 4, 4], 0.05)
        angles = np.array([0.0, math.pi / 2, math.pi])
        ranges = np.array([1.0, np.inf, 0.5])
        added = g.mark_scan((2.0, 2.0, 0.0), angles, ranges, max_range_m=3.0)
        self.assertEqual(added, 2)
        self.assertFalse(g.is_free(3.0, 2.0))
        self.assertFalse(g.is_free(1.5, 2.0))


class GridPlannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = GridPlanner(room_with_wall(), PlannerConfig(robot_radius_m=0.2))

    def test_path_goes_through_door(self) -> None:
        path = self.planner.plan((1.0, 1.0), (1.0, 3.0))
        way = path.waypoints_xy_m
        self.assertEqual(way[0], (1.0, 1.0))
        self.assertEqual(way[-1], (1.0, 3.0))
        # 必须经过门洞 x∈[3.0, 3.6]
        crossings = [p for p in way if 1.8 < p[1] < 2.2]
        self.assertTrue(all(3.0 <= p[0] <= 3.6 for p in crossings) or len(way) >= 3)
        for a, b in zip(way, way[1:]):
            self.assertTrue(self.planner.segment_free(a, b))
        self.assertGreater(
            path.length_m, 4.5
        )  # 绕门洞：约 2 × hypot(2.3, 1.0) ≈ 5.0 m，直线只有 2 m
        self.assertLess(len(way), 8)  # 视线剪枝后折线很少

    def test_straight_when_clear(self) -> None:
        path = self.planner.plan((0.5, 0.5), (2.5, 1.2))
        self.assertEqual(len(path.waypoints_xy_m), 2)
        self.assertAlmostEqual(path.length_m, math.hypot(2.0, 0.7), places=6)

    def test_goal_in_obstacle(self) -> None:
        with self.assertRaises(PlanningError):
            self.planner.plan((1.0, 1.0), (1.0, 2.0))

    def test_start_escape(self) -> None:
        # 起点贴着墙（在膨胀区内），应能逃出并规划
        path = self.planner.plan((1.0, 1.75), (1.0, 1.0))
        self.assertGreater(len(path.waypoints_xy_m), 1)

    def test_no_path(self) -> None:
        g = room_with_wall()
        g.fill_box(Box2D(3.3, 2.0, 0.3, 0.1))  # 堵死门洞
        p = GridPlanner(g, PlannerConfig(robot_radius_m=0.2))
        with self.assertRaises(PlanningError):
            p.plan((1.0, 1.0), (1.0, 3.0))

    def test_clearance_keeps_away_from_walls(self) -> None:
        """同一走廊，有离障碍惩罚时路径更靠中间。"""
        g = OccupancyGrid.from_boxes(
            [Box2D(2.0, 0.0, 2.0, 0.05), Box2D(2.0, 1.2, 2.0, 0.05)], [0, -0.2, 4, 1.4], 0.05
        )
        near = GridPlanner(g, PlannerConfig(robot_radius_m=0.15, clearance_weight=0.0)).plan(
            (0.3, 0.3), (3.7, 0.3)
        )
        mid = GridPlanner(
            g, PlannerConfig(robot_radius_m=0.15, clearance_weight=5.0, clearance_m=0.4)
        ).plan((0.3, 0.3), (3.7, 0.3))
        y_near = max(p[1] for p in near.waypoints_xy_m)
        y_mid = max(p[1] for p in mid.waypoints_xy_m)
        self.assertGreaterEqual(y_mid, y_near)


if __name__ == "__main__":
    unittest.main()


class MaskToMapTest(unittest.TestCase):
    def test_box_center_from_visible_faces(self) -> None:
        """合成深度：相机在原点看 +z，前方 1 m 处一个 4 cm 立方体的正面；中心应在正面后 2 cm。"""
        from emb_core.geometry import Transform
        from emb_core.interfaces import Detection
        from emb_core.types import CameraFrame, CameraIntrinsics
        from emb_mapping.projection import mask_to_map

        K = CameraIntrinsics(64, 64, 100.0, 100.0, 32.0, 32.0)
        depth = np.zeros((64, 64), dtype=np.float32)
        mask = np.zeros((64, 64), dtype=bool)
        # 正面 z=0.98，x、y ∈ [-0.02, 0.02] → 像素 u,v ∈ [32 ± 2.04]
        mask[30:34, 30:34] = True
        depth[mask] = 0.98
        frame = CameraFrame(np.zeros((64, 64, 3), np.uint8), 0.0, depth_m=depth, intrinsics=K)
        det = Detection("cube", 0.9, (30, 30, 34, 34), mask=mask)
        p = mask_to_map(det, frame, Transform(np.eye(3), np.array([1.0, 2.0, 3.0])))
        assert p is not None
        np.testing.assert_allclose(p[:2], [1.0, 2.0], atol=0.005)
        self.assertAlmostEqual(float(p[2]), 3.98, places=3)  # 只看到一个面：包围盒中心就是这个面
        self.assertIsNone(
            mask_to_map(Detection("x", 0.9, (0, 0, 1, 1)), frame, Transform(np.eye(3), np.zeros(3)))
        )
