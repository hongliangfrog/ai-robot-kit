from __future__ import annotations

import unittest

import numpy as np

from emb_core.geometry import Transform
from emb_core.ik import IKOptions, jacobian, solve_ik, solve_ik_multistart
from emb_core.kinematics import KinematicChain

ARM6 = {
    "name": "arm6",
    "joints": [
        {"name": "a", "xyz_m": [0, 0, 0.1], "axis": [0, 0, 1]},
        {"name": "b", "xyz_m": [0, 0, 0.05], "axis": [0, 1, 0]},
        {"name": "c", "xyz_m": [0.25, 0, 0], "axis": [0, 1, 0]},
        {"name": "d", "xyz_m": [0.2, 0, 0], "axis": [1, 0, 0]},
        {"name": "e", "xyz_m": [0.05, 0, 0], "axis": [0, 1, 0]},
        {"name": "f", "xyz_m": [0.05, 0, 0], "axis": [1, 0, 0]},
    ],
    "tool": {"xyz_m": [0.08, 0, 0]},
}
LO, HI = np.full(6, -2.5), np.full(6, 2.5)


class TestJacobian(unittest.TestCase):
    def test_matches_finite_difference(self) -> None:
        chain = KinematicChain.from_dict(ARM6)
        rng = np.random.default_rng(0)
        for _ in range(5):
            q = rng.uniform(-1.5, 1.5, 6)
            J = jacobian(chain, q)
            h = 1e-6
            for i in range(6):
                dq = np.zeros(6)
                dq[i] = h
                p1, p0 = chain.tcp_position_m(q + dq), chain.tcp_position_m(q - dq)
                np.testing.assert_allclose(J[:3, i], (p1 - p0) / (2 * h), atol=1e-6)


class TestIK(unittest.TestCase):
    def test_full_pose_roundtrip(self) -> None:
        chain = KinematicChain.from_dict(ARM6)
        rng = np.random.default_rng(1)
        solved = 0
        for _ in range(20):
            q_true = rng.uniform(-1.2, 1.2, 6)
            target = chain.forward(q_true)
            r = solve_ik_multistart(chain, target, q_true + rng.normal(0, 0.3, 6), LO, HI)
            if r.success:
                solved += 1
                T = chain.forward(r.q_rad)
                self.assertLess(float(np.linalg.norm(T.translation_m - target.translation_m)), 1e-3)
                self.assertTrue(np.all(r.q_rad >= LO - 1e-12) and np.all(r.q_rad <= HI + 1e-12))
        self.assertGreaterEqual(solved, 18)

    def test_position_only_for_underactuated(self) -> None:
        chain = KinematicChain.from_dict({**ARM6, "joints": ARM6["joints"][:3]})
        # 从奇异位形（肘部伸直）出发，阻尼最小二乘仍应收敛
        target = Transform(np.eye(3), chain.tcp_position_m([0.3, 0.4, -0.6]))
        r = solve_ik(chain, target, np.zeros(3), options=IKOptions(position_only=True))
        self.assertTrue(r.success, r)
        self.assertLess(r.position_error_m, 1e-4)

    def test_unreachable_reports_failure(self) -> None:
        chain = KinematicChain.from_dict(ARM6)
        target = Transform.from_xyz_rpy([5.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        r = solve_ik(chain, target, np.zeros(6), LO, HI)
        self.assertFalse(r.success)
        self.assertEqual(r.reason, "not_converged")
        self.assertGreater(r.position_error_m, 1.0)

    def test_respects_limits(self) -> None:
        chain = KinematicChain.from_dict({**ARM6, "joints": ARM6["joints"][:3]})
        target = chain.forward([2.0, 0.3, 0.3])
        lo, hi = np.array([-0.5, -2, -2]), np.array([0.5, 2, 2])
        r = solve_ik(chain, target, np.zeros(3), lo, hi, IKOptions(position_only=True))
        self.assertFalse(r.success)
        self.assertTrue(np.all(r.q_rad <= hi + 1e-12))


if __name__ == "__main__":
    unittest.main()
