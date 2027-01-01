"""控制导航待办 P1 ~ P4：Dubins / Hybrid A*、D* Lite、拓扑路网、路径有效性检查。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.errors import PlanningError


class DubinsTest(unittest.TestCase):
    def test_straight_and_sample_end(self) -> None:
        from emb_mapping import dubins

        L, w = dubins.shortest((0, 0, 0), (2, 0, 0), 0.5)
        self.assertAlmostEqual(L, 2.0, places=6)
        L, w = dubins.shortest((0, 0, 0), (0, 2, math.pi), 1.0)
        pts = dubins.sample((0, 0, 0), w, 1.0, 0.01)
        self.assertLess(math.hypot(pts[-1][0] - 0, pts[-1][1] - 2), 0.02)
        self.assertAlmostEqual(L, math.pi, places=4)  # 半圆


class HybridAStarTest(unittest.TestCase):
    def test_plans_around_wall_respecting_heading(self) -> None:
        from emb_mapping.hybrid_astar import HybridAStar, HybridConfig
        from emb_mapping.occupancy import Box2D, OccupancyGrid

        # 墙：x 1.4~1.6，y −1.5~0.6（中心 + 半尺寸），只能从上方 y > 0.6 绕过
        g = OccupancyGrid.from_boxes([Box2D(1.5, -0.45, 0.1, 1.05)], [0.0, -1.5, 3.0, 1.5], 0.05)
        h = HybridAStar(g.inflate(0.15), HybridConfig(min_turn_radius_m=0.3, max_expansions=50000))
        p = h.plan((0.3, 0.0, 0.0), (2.6, 0.0, 0.0))
        self.assertLess(math.hypot(p.waypoints_xy_m[-1][0] - 2.6, p.waypoints_xy_m[-1][1]), 0.12)
        self.assertTrue(all(h._free(x, y) for x, y in p.waypoints_xy_m))
        self.assertTrue(any(y > 0.6 for _, y in p.waypoints_xy_m))  # 从墙上方绕过
        with self.assertRaises(PlanningError):
            h.plan((0.3, 0.0, 0.0), (1.5, 0.0, 0.0))  # 目标在墙里


class DStarLiteTest(unittest.TestCase):
    def test_incremental_replan(self) -> None:
        from emb_mapping.dstar_lite import DStarLite

        occ = np.zeros((20, 30), bool)
        ds = DStarLite(occ, (2, 10), (27, 10))
        p1 = ds.plan()
        self.assertEqual(p1[0], (2, 10))
        self.assertEqual(p1[-1], (27, 10))
        full = ds.expansions
        ds.move_to(p1[3])
        ds.update_cells([(15, y, True) for y in range(3, 17)])  # 前方出现墙（留上下缺口）
        p2 = ds.plan()
        self.assertEqual(p2[-1], (27, 10))
        self.assertTrue(all(not (x == 15 and 3 <= y < 17) for x, y in p2))
        self.assertGreater(full, 0)
        ds.update_cells([(15, y, True) for y in range(0, 20)])  # 完全堵死
        self.assertEqual(ds.plan(), [])


class RouteGraphTest(unittest.TestCase):
    def _g(self):  # type: ignore[no-untyped-def]
        from emb_mapping.route_graph import RouteGraph

        return RouteGraph.from_dict(
            {
                "nodes": [
                    {"id": "a", "x": 0, "y": 0},
                    {"id": "b", "x": 2, "y": 0},
                    {"id": "c", "x": 2, "y": 2},
                    {"id": "d", "x": 0, "y": 2},
                ],
                "edges": [
                    {"from": "a", "to": "b", "speed_limit": 0.2},
                    {"from": "b", "to": "c"},
                    {"from": "a", "to": "d"},
                    {"from": "d", "to": "c", "bidirectional": False, "cost_mult": 3.0},
                ],
            }
        )

    def test_route_oneway_closure_speed(self) -> None:
        g = self._g()
        r = g.route((0.1, 0.0), (2.0, 2.1))
        self.assertEqual(r.nodes, ["a", "b", "c"])  # d→c 代价倍率 3
        self.assertEqual(g.speed_limit_at(r, (1.0, 0.0)), 0.2)
        g.close("a", "b")
        self.assertEqual(g.route((0.1, 0.0), (2.0, 2.1)).nodes, ["a", "d", "c"])
        with self.assertRaises(PlanningError):
            g.shortest("c", "d")  # d→c 是单行道；c→b→a→d 的 b→a 已封闭

    def test_planner_fallback(self) -> None:
        from emb_mapping.route_graph import RoutePlanner

        class Grid:
            called = 0

            def segment_free(self, a, b):  # type: ignore[no-untyped-def]
                return False

            def plan(self, s, g):  # type: ignore[no-untyped-def]
                Grid.called += 1
                return "grid"

        rp = RoutePlanner(self._g(), Grid())
        self.assertEqual(rp.plan((0, 0), (2, 2)), "grid")
        self.assertEqual(Grid.called, 1)


class PathCheckTest(unittest.TestCase):
    def test_first_blocked(self) -> None:
        from emb_mapping.path_check import first_blocked

        cost = lambda x, y: 254 if 1.0 <= x <= 1.1 else 0
        d = first_blocked([(0, 0), (2, 0)], cost)
        self.assertAlmostEqual(d, 1.0, places=6)
        self.assertIsNone(first_blocked([(0, 0), (2, 0)], cost, max_check_m=0.8))
        self.assertIsNone(first_blocked([(0, 0), (2, 0)], lambda x, y: 255))  # 未知不算阻挡


if __name__ == "__main__":
    unittest.main()
