"""平台缺口 G3：ROS 2 消息转换（不依赖 rclpy）。"""

from __future__ import annotations

import math
import unittest

import numpy as np


class ConvertTest(unittest.TestCase):
    def test_stamp_twist_pose(self) -> None:
        from emb_core.types import BaseVelocity, Pose2D
        from emb_ros import convert as cv

        self.assertAlmostEqual(cv.stamp_from_ros(cv.stamp_to_ros(12.25)), 12.25)
        tw = cv.twist_from(BaseVelocity(0.2, -0.1, 0.5))
        self.assertEqual(cv.twist_to(tw, 1.0), BaseVelocity(0.2, -0.1, 0.5, 1.0))
        with self.assertRaises(ValueError):
            cv.twist_to({"linear": {"x": float("nan"), "y": 0}, "angular": {"z": 0}}, 0.0)
        p = cv.pose_stamped_to(cv.pose_stamped_from(Pose2D(1.0, 2.0, 2.5), 0.0))
        self.assertAlmostEqual(p.yaw_rad, 2.5)

    def test_scan_roundtrip_and_validation(self) -> None:
        from emb_ros import convert as cv

        a = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        r = np.full(360, 2.0)
        r[10] = np.inf
        msg = cv.laserscan_from(a, r, 0.0)
        a2, r2 = cv.laserscan_to(msg)
        self.assertTrue(np.allclose(a2, a))
        self.assertTrue(np.isinf(r2[10]))
        with self.assertRaises(ValueError):
            cv.laserscan_from(np.array([0.0, 0.1, 0.5]), np.ones(3), 0.0)  # 非等间隔

    def test_transform_and_map(self) -> None:
        from emb_core.geometry import Transform
        from emb_mapping.occupancy import Box2D, OccupancyGrid
        from emb_ros import convert as cv

        T = Transform.from_xyz_rpy([1, 2, 3], [0.1, 0.2, 0.3])
        parent, child, T2, t = cv.transform_to(cv.transform_from(T, "map", "odom", 5.0))
        self.assertEqual((parent, child, t), ("map", "odom", 5.0))
        self.assertTrue(
            np.allclose(T2.rotation, T.rotation) and np.allclose(T2.translation_m, T.translation_m)
        )
        g = OccupancyGrid.from_boxes(
            [Box2D(0.5, 0.5, 0.1, 0.1)], [0.0, 0.0, 1.0, 1.0], 0.05
        )  # 中心 + 半尺寸
        back = cv.occupancy_to(cv.occupancy_from(g, 0.0))
        self.assertTrue(np.array_equal(back["grid"], g.grid))
        self.assertEqual(back["origin_xy_m"], g.origin_xy_m)
        msg = cv.occupancy_from(g, 0.0)
        msg["data"][0] = -1
        self.assertEqual(int(cv.occupancy_to(msg)["grid"].ravel()[0]), 1)  # 未知按占据

    def test_joint_state(self) -> None:
        from emb_ros import convert as cv

        m = cv.joint_state_from(["a", "b"], [0.1, 0.2], 0.0)
        self.assertEqual(m["name"], ["a", "b"])
        with self.assertRaises(ValueError):
            cv.joint_state_from(["a"], [0.1, 0.2], 0.0)


if __name__ == "__main__":
    unittest.main()
