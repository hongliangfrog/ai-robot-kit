"""迭代 v52：手臂静力矩。"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


class StaticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from emb_core.hardware import HardwareSpec

        cls.spec = HardwareSpec.load(ROOT / "configs" / "hardware" / "wheeled_humanoid.yaml")

    def test_pan_axis_carries_no_gravity(self) -> None:
        """竖直的 shoulder_pan 轴不受重力矩。"""
        from emb_core.statics import gravity_torques

        t = gravity_torques(self.spec, "left", np.zeros(5), payload_kg=0.2)
        self.assertLess(abs(t[0]), 1e-6)

    def test_payload_moment_matches_hand_calc(self) -> None:
        """零位（臂水平前伸）时 shoulder_lift 上负载力矩 ≈ m·g·水平力臂。"""
        from emb_core.statics import gravity_torques

        s = self.spec
        t0 = gravity_torques(s, "left", np.zeros(5), 0.0)
        t1 = gravity_torques(s, "left", np.zeros(5), 0.5)
        chain = s.arm_chain("left", from_chassis=True)
        tcp = chain.forward(np.zeros(5)).translation_m
        mount = (
            np.array(s.arm_mount("left"))
            + np.array(s.arm_joints[0].origin)
            + np.array(s.arm_joints[1].origin)
        )
        arm = tcp[0] - mount[0]
        self.assertAlmostEqual(abs(t1[1] - t0[1]), 0.5 * 9.81 * arm, delta=1e-3)

    def test_worst_case_report(self) -> None:
        from emb_core.statics import worst_case

        r = worst_case(self.spec, "left", n=300)
        self.assertEqual(set(r["joints"]), set(self.spec.arm_joint_names))
        self.assertIn("ok", r)
        self.assertTrue(all(math.isfinite(v["max_nm"]) for v in r["joints"].values()))

    def test_max_payload_monotone(self) -> None:
        from emb_core.statics import max_payload

        q_fold = np.array([0.0, -1.2, 1.4, 0.4, 0.0])  # 收拢：力臂短
        self.assertGreater(
            max_payload(self.spec, "left", q_fold), max_payload(self.spec, "left", np.zeros(5))
        )


if __name__ == "__main__":
    unittest.main()
