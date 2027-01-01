from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.errors import ConfigError
from emb_core.geometry import Transform
from emb_core.gripper import GripperSpec
from emb_core.trajectory import (
    cartesian_path,
    duration_for,
    joint_path,
    min_jerk,
    rotation_between,
    slerp,
)


class TestTrajectory(unittest.TestCase):
    def test_min_jerk_boundaries(self) -> None:
        self.assertEqual(min_jerk(0.0), 0.0)
        self.assertEqual(min_jerk(1.0), 1.0)
        self.assertAlmostEqual(min_jerk(0.5), 0.5)
        h = 1e-5
        self.assertLess(abs(min_jerk(h) - min_jerk(0.0)) / h, 1e-3)  # 起点速度为零

    def test_slerp_midpoint_and_short_arc(self) -> None:
        a = Transform.from_xyz_rpy([0, 0, 0], [0, 0, 0])
        b = Transform.from_xyz_rpy([1, 0, 0], [0, 0, math.pi / 2])
        path = cartesian_path(a, b, 1.0, 0.25)
        self.assertEqual(len(path), 4)
        np.testing.assert_allclose(path[-1].translation_m, [1, 0, 0], atol=1e-12)
        self.assertAlmostEqual(rotation_between(path[-1], b), 0.0, places=6)
        mid = slerp(a.quat_xyzw(), b.quat_xyzw(), 0.5)
        self.assertAlmostEqual(float(np.linalg.norm(mid)), 1.0)

    def test_joint_path_and_duration(self) -> None:
        p = joint_path([0.0, 1.0], [1.0, 1.0], 0.5, 0.1)
        self.assertEqual(p.shape, (5, 2))
        np.testing.assert_allclose(p[-1], [1.0, 1.0])
        self.assertTrue(np.all(np.diff(p[:, 0]) > 0))
        self.assertAlmostEqual(duration_for(0.3, 0.15), 3.75)


class TestGripper(unittest.TestCase):
    def test_mapping(self) -> None:
        g = GripperSpec("gripper", open_rad=1.0, closed_rad=0.0)
        self.assertEqual(g.position(0.5), 0.5)
        self.assertEqual(g.opening(2.0), 1.0)
        self.assertEqual(g.index_in(["a", "gripper"]), 1)
        with self.assertRaises(ConfigError):
            g.index_in(["a"])
        with self.assertRaises(ConfigError):
            GripperSpec("g", 0.5, 0.5)
        inverted = GripperSpec.from_dict({"joint": "g", "open_rad": -1.0, "closed_rad": 0.5})
        self.assertAlmostEqual(inverted.opening(0.5), 0.0)


if __name__ == "__main__":
    unittest.main()
