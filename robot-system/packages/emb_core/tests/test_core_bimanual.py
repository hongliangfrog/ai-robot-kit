"""迭代 v53 ~ v54：双臂协作区与臂间距离。"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


class SegmentTest(unittest.TestCase):
    def test_segment_distance_cases(self) -> None:
        from emb_core.self_collision import segment_distance

        z = np.zeros(3)
        self.assertAlmostEqual(
            segment_distance(
                z, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([1.0, 1.0, 0])
            ),
            1.0,
        )  # 平行
        self.assertAlmostEqual(
            segment_distance(
                np.array([-1.0, 0, 0]),
                np.array([1.0, 0, 0]),
                np.array([0, -1.0, 0.5]),
                np.array([0, 1.0, 0.5]),
            ),
            0.5,
        )  # 交叉
        self.assertAlmostEqual(
            segment_distance(z, z, np.array([3.0, 4.0, 0]), np.array([3.0, 4.0, 0])), 5.0
        )  # 点—点
        self.assertAlmostEqual(
            segment_distance(
                z, np.array([1.0, 0, 0]), np.array([2.0, 0, 0]), np.array([3.0, 0, 0])
            ),
            1.0,
        )  # 共线不相交


class BimanualTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from emb_core.hardware import HardwareSpec

        cls.spec = HardwareSpec.load(ROOT / "configs" / "hardware" / "wheeled_humanoid.yaml")

    def test_zero_pose_arms_apart(self) -> None:
        from emb_core.self_collision import arm_min_distance

        d = arm_min_distance(self.spec, np.zeros(5), np.zeros(5))
        self.assertGreater(d, 0.2)  # 零位双臂平行前伸，间距约 0.32 − 半径

    def test_arms_crossing_detected(self) -> None:
        from emb_core.self_collision import arm_min_distance

        # 两臂 shoulder_pan 各向内转 ~ 55°：手在中线附近相遇
        ql = np.array([-math.radians(55), 0, 0, 0, 0])
        qr = np.array([math.radians(55), 0, 0, 0, 0])
        self.assertLess(arm_min_distance(self.spec, ql, qr), 0.05)

    def test_shared_region(self) -> None:
        from emb_core.workspace import bimanual_reachable, from_spec, shared_region

        L = from_spec(self.spec, "left", n=4000)
        R = from_spec(self.spec, "right", n=4000)
        sh = shared_region(L, R)
        self.assertGreater(len(sh.occupied), 0)
        self.assertLess(abs(float(np.median(sh.points[:, 1]))), 0.1)  # 协作区在中线附近
        c = sh.points[len(sh.points) // 2]
        self.assertTrue(bimanual_reachable(L, R, c, 0.0))
        self.assertFalse(bimanual_reachable(L, R, [3.0, 0.0, 0.8], 0.1))


if __name__ == "__main__":
    unittest.main()
