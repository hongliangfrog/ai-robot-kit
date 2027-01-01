"""控制导航待办 C6：碰撞监控（多边形 stop / slowdown / approach）。"""

from __future__ import annotations

import unittest

import numpy as np


class CollisionMonitorTest(unittest.TestCase):
    def _mon(self):  # type: ignore[no-untyped-def]
        from emb_safety.collision_monitor import CollisionMonitor

        return CollisionMonitor.from_config(
            {
                "polygons": [
                    {"name": "stop", "action": "stop", "box": [0.0, 0.4, -0.3, 0.3]},
                    {
                        "name": "slow",
                        "action": "slowdown",
                        "box": [0.0, 0.8, -0.4, 0.4],
                        "slowdown_ratio": 0.5,
                    },
                    {
                        "name": "fp",
                        "action": "approach",
                        "box": [-0.3, 0.3, -0.3, 0.3],
                        "time_before_collision": 2.0,
                    },
                ]
            }
        )

    def test_actions(self) -> None:
        m = self._mon()
        far = np.array([[3.0, 0.0]] * 5)
        self.assertEqual(m.process((0.3, 0.0, 0.0), far).action, "")
        near = np.array([[0.35, 0.0]] * 5)
        r = m.process((0.3, 0.0, 0.0), near)
        self.assertEqual((r.action, r.cmd), ("stop", (0.0, 0.0, 0.0)))
        mid = np.array([[0.7, 0.0]] * 5)
        r = m.process((0.2, 0.0, 0.0), mid)
        self.assertLessEqual(r.scale, 0.5)  # slowdown 或 approach（取更严格者）
        self.assertIn(r.action, ("slowdown", "approach"))

    def test_min_points_filters_noise(self) -> None:
        m = self._mon()
        r = m.process((0.3, 0.0, 0.0), np.array([[0.2, 0.0]]))  # 单个噪点
        self.assertNotEqual(r.action, "stop")

    def test_approach_scales_with_ttc_and_ignores_reverse(self) -> None:
        from emb_safety.collision_monitor import CollisionMonitor

        m = CollisionMonitor.from_config(
            {
                "polygons": [
                    {
                        "name": "fp",
                        "action": "approach",
                        "box": [-0.3, 0.3, -0.3, 0.3],
                        "time_before_collision": 2.0,
                    }
                ]
            }
        )
        pts = np.array([[0.9, 0.0]] * 5)
        r = m.process((0.3, 0.0, 0.0), pts)  # 0.6 m / 0.3 m/s ≈ 2 s 边界 → 小幅降速
        r2 = m.process((0.6, 0.0, 0.0), pts)  # 更快 → 碰撞时间更短 → 缩放更多
        self.assertLess(r2.scale, r.scale + 1e-9)
        self.assertEqual(m.process((-0.3, 0.0, 0.0), pts).scale, 1.0)  # 后退远离：不降速

    def test_stale_source_stops(self) -> None:
        from emb_safety.collision_monitor import CollisionMonitor

        m = CollisionMonitor.from_config(
            {
                "source_timeout_s": 0.2,
                "polygons": [{"name": "stop", "action": "stop", "box": [0.0, 0.4, -0.3, 0.3]}],
            }
        )
        far = np.array([[3.0, 0.0]] * 5)
        self.assertEqual(m.process((0.3, 0.0, 0.0), far, stamp=1.0, now=1.1).action, "")
        r = m.process((0.3, 0.0, 0.0), far, stamp=1.0, now=1.5)
        self.assertEqual((r.action, r.cmd), ("stale", (0.0, 0.0, 0.0)))
        self.assertEqual(m.process((0.3, 0.0, 0.0), far).action, "")  # 不给时间戳：不检查

    def test_release_hysteresis(self) -> None:
        from emb_safety.collision_monitor import CollisionMonitor

        m = CollisionMonitor.from_config(
            {
                "polygons": [
                    {
                        "name": "stop",
                        "action": "stop",
                        "box": [0.0, 0.4, -0.3, 0.3],
                        "release_s": 0.5,
                    }
                ]
            }
        )
        near, far = np.array([[0.3, 0.0]] * 5), np.array([[3.0, 0.0]] * 5)
        self.assertEqual(m.process((0.3, 0, 0), near, now=0.0).scale, 0.0)
        self.assertEqual(m.process((0.3, 0, 0), far, now=0.3).scale, 0.0)  # 人刚离开：保持
        self.assertEqual(m.process((0.3, 0, 0), far, now=0.6).scale, 1.0)  # 超过释放时间：解除

    def test_limit_action_keeps_direction(self) -> None:
        from emb_safety.collision_monitor import CollisionMonitor

        m = CollisionMonitor.from_config(
            {
                "polygons": [
                    {
                        "name": "lim",
                        "action": "limit",
                        "box": [0.0, 1.0, -0.5, 0.5],
                        "linear_limit": 0.1,
                        "angular_limit": 0.3,
                    }
                ]
            }
        )
        r = m.process((0.3, 0.4, 0.2), np.array([[0.5, 0.0]] * 5))
        self.assertEqual(r.action, "limit")
        self.assertAlmostEqual(float(np.hypot(r.cmd[0], r.cmd[1])), 0.1, places=9)
        self.assertAlmostEqual(r.cmd[1] / r.cmd[0], 0.4 / 0.3, places=9)
        self.assertEqual(
            m.process((0.05, 0.0, 0.1), np.array([[0.5, 0.0]] * 5)).scale, 1.0
        )  # 已低于上限

    def test_scan_points_and_validation(self) -> None:
        from emb_safety.collision_monitor import CollisionMonitor, Zone

        p = CollisionMonitor.scan_points(np.array([0.0, np.pi / 2]), np.array([1.0, np.inf]))
        self.assertEqual(p.shape, (1, 2))
        with self.assertRaises(ValueError):
            CollisionMonitor([Zone("x", "brake", ((0, 0), (1, 0), (1, 1)))])


if __name__ == "__main__":
    unittest.main()
