"""迭代 v57 ~ v58：限位余量与可操作度。"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


class JointToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from emb_core.hardware import HardwareSpec

        cls.spec = HardwareSpec.load(ROOT / "configs" / "hardware" / "wheeled_humanoid.yaml")

    def test_stow_pose_has_margin(self) -> None:
        from emb_core.joint_tools import check_poses

        self.assertEqual(check_poses(self.spec, {"stow": self.spec.raw["arms"]["stow_rad"]}), [])

    def test_near_limit_flagged(self) -> None:
        from emb_core.joint_tools import check_poses, limit_margin

        q = [j.upper - 0.01 for j in self.spec.arm_joints]
        self.assertTrue(np.all(limit_margin(self.spec, q) < 0.02))
        probs = check_poses(self.spec, {"edge": q, "short": [0.0]})
        self.assertEqual(len(probs), 2)

    def test_manipulability(self) -> None:
        from emb_core.joint_tools import condition_number, manipulability

        ch = self.spec.arm_chain("left")
        bent = np.array([0.0, -0.8, 1.2, 0.3, 0.0])
        straight = np.zeros(5)  # 零位：肘直，接近奇异
        self.assertGreater(manipulability(ch, bent), manipulability(ch, straight))
        self.assertLess(condition_number(ch, bent), condition_number(ch, straight))


if __name__ == "__main__":
    unittest.main()
