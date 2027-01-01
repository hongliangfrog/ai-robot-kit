"""EKF 状态估计 + 长期记忆 + 场景图时间历史（差距 §2）。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_core.types import Pose2D
from emb_mapping.memory import PlacementMemory
from emb_mapping.scene_graph import SceneGraph, Surface
from emb_mapping.state_estimator import PlanarEKF


class EKFTest(unittest.TestCase):
    def test_fuses_drifting_odometry_with_scans(self) -> None:
        rng = np.random.default_rng(0)
        ekf = PlanarEKF()
        ekf.reset(Pose2D(0, 0, 0))
        truth = np.zeros(3)
        odom_only = np.zeros(3)
        for k in range(200):
            dx, dyaw = 0.02, 0.01
            truth = np.array(
                [
                    truth[0] + math.cos(truth[2]) * dx,
                    truth[1] + math.sin(truth[2]) * dx,
                    truth[2] + dyaw,
                ]
            )
            # 里程计有系统偏差（打滑：转角多报 20%）
            mdx, mdyaw = dx * 1.03, dyaw * 1.2
            odom_only = np.array(
                [
                    odom_only[0] + math.cos(odom_only[2]) * mdx,
                    odom_only[1] + math.sin(odom_only[2]) * mdx,
                    odom_only[2] + mdyaw,
                ]
            )
            ekf.predict(mdx, 0.0, mdyaw)
            if k % 5 == 0:
                z = truth + rng.normal(0, [0.01, 0.01, 0.005])
                ekf.update_pose(Pose2D(*z), score=0.9)
        err_ekf = float(np.hypot(*(ekf.x[:2] - truth[:2])))
        err_odom = float(np.hypot(*(odom_only[:2] - truth[:2])))
        self.assertLess(err_ekf, 0.05)
        self.assertGreater(err_odom, 4 * err_ekf)
        self.assertFalse(ekf.health().lost)
        self.assertGreater(ekf.health().confidence, 0.5)

    def test_gyro_replaces_wheel_rotation(self) -> None:
        a, b = PlanarEKF(), PlanarEKF()
        for f in (a, b):
            f.reset(Pose2D(0, 0, 0))
        for _ in range(50):
            a.predict(0.0, 0.0, 0.05)  # 轮子打滑，报转了
            b.predict(0.0, 0.0, 0.05, gyro_dyaw=0.0)  # 陀螺仪说没转
        self.assertAlmostEqual(float(b.x[2]), 0.0)
        self.assertGreater(abs(float(a.x[2])), 2.0)

    def test_outlier_gating_and_lost(self) -> None:
        f = PlanarEKF()
        f.reset(Pose2D(1, 1, 0), std_xy=0.02, std_yaw=0.02)
        self.assertFalse(f.update_pose(Pose2D(3, 1, 0), 0.9))  # 2 m 外的错误匹配被拒绝
        self.assertAlmostEqual(float(f.x[0]), 1.0)
        self.assertTrue(f.update_pose(Pose2D(1.01, 1.0, 0.0), 0.9))
        for _ in range(8):
            f.update_pose(Pose2D(5, 5, 0), 0.9)
        self.assertTrue(f.health().lost)  # 连续拒绝 → 丢失
        g = PlanarEKF()
        g.reset(Pose2D(0, 0, 0))
        for _ in range(400):
            g.predict(0.2, 0.0, 0.2)  # 只有预测、没有激光观测，协方差持续增长
        self.assertTrue(g.health().lost)


class MemoryTest(unittest.TestCase):
    def test_learns_and_decays(self) -> None:
        m = PlacementMemory(half_life_s=100.0, prior_weight=0.5)
        prior = ["table", "counter"]
        self.assertEqual(m.likely("cup", 0.0, prior), ["table", "counter"])  # 没数据：常识先验
        for t in range(5):
            m.observe("cup", "desk", float(t))
        self.assertEqual(m.likely("cup", 10.0, prior)[0], "desk")  # 学到了
        self.assertEqual(m.likely("cup", 2000.0, prior)[0], "table")  # 很久以前的淡出
        m.observe("object", "desk", 0.0)  # 无类别不记
        self.assertNotIn("object", m.events)
        self.assertEqual(
            m.likely("cup", 10.0, prior, surfaces=["counter", "tv"]), ["counter", "tv"]
        )

    def test_persistence(self) -> None:
        m = PlacementMemory()
        m.observe("mug", "counter", 5.0)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mem" / "placement.json"
            m.save(p)
            m2 = PlacementMemory.load(p)
            self.assertEqual(m2.events, m.events)
            self.assertEqual(PlacementMemory.load(Path(d) / "none.json").events, {})


class SceneGraphHistoryTest(unittest.TestCase):
    def test_moves_recorded_and_memory_hook(self) -> None:
        g = SceneGraph(
            [Surface("table", (0, 0, 1, 1), 0.75), Surface("counter", (2, 0, 3, 1), 0.92)]
        )
        seen: list[tuple[str, str]] = []
        g.on_surface_change = lambda cat, s, t: seen.append((cat, s))
        o = g.observe("cup", np.array([0.5, 0.5, 0.78]), 1.0, 0.9)
        g.mark_held(o.id, "right")
        g.mark_placed(o.id, np.array([2.5, 0.5, 0.95]), 5.0)
        moves = g.moves_of(o.id)
        self.assertEqual(moves[0][1:], (None, "table"))
        self.assertEqual(moves[-1][2], "counter")
        self.assertEqual(seen, [("cup", "table"), ("cup", "counter")])


if __name__ == "__main__":
    unittest.main()
