"""迭代 v51：手臂可达空间。"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


class WorkspaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from emb_core.hardware import HardwareSpec
        from emb_core.workspace import from_spec

        cls.spec = HardwareSpec.load(ROOT / "configs" / "hardware" / "wheeled_humanoid.yaml")
        cls.left = from_spec(cls.spec, "left", n=5000)

    def test_zero_pose_reachable(self) -> None:
        tcp = self.spec.arm_chain("left", from_chassis=True).forward(np.zeros(5)).translation_m
        self.assertTrue(self.left.is_reachable(tcp))

    def test_far_point_unreachable(self) -> None:
        self.assertFalse(self.left.is_reachable([2.0, 0.0, 0.8]))
        self.assertFalse(self.left.is_reachable([0.0, 0.0, 0.1]))  # 底盘内部

    def test_reach_bounded_by_link_lengths(self) -> None:
        mount = np.array(self.spec.arm_mount("left"))
        d = np.linalg.norm(self.left.points - (mount + np.array([0, 0, 0.06])), axis=1)
        self.assertLessEqual(float(d.max()), self.spec.arm_reach_m() + 1e-6)

    def test_reach_table(self) -> None:
        t = self.left.reach_table([0.75, 0.92])
        self.assertEqual(len(t), 2)
        self.assertTrue(all(r["max_m"] >= r["min_m"] for r in t if r["max_m"] == r["max_m"]))

    def test_deterministic(self) -> None:
        from emb_core.workspace import from_spec

        a = from_spec(self.spec, "right", n=500)
        b = from_spec(self.spec, "right", n=500)
        np.testing.assert_array_equal(a.points, b.points)


if __name__ == "__main__":
    unittest.main()
