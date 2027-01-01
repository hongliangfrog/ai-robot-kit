"""控制导航待办 C1 / C2：速度平滑器、LQR。"""

from __future__ import annotations

import unittest

import numpy as np


class VelocitySmootherTest(unittest.TestCase):
    def test_accel_limited_and_direction_kept(self) -> None:
        from emb_core.velocity_smoother import SmootherConfig, VelocitySmoother

        vs = VelocitySmoother(
            SmootherConfig(max_accel=(0.5, 0.5, 1.0), max_decel=(-1.0, -1.0, -2.0))
        )
        vs.step((0.4, 0.2, 0.0), 0.0)
        vx, vy, _ = vs.step((0.4, 0.2, 0.0), 0.1)
        self.assertAlmostEqual(vx, 0.05, places=6)  # 0.5 m/s² × 0.1 s
        self.assertAlmostEqual(vy / vx, 0.5, places=6)  # 同比例缩放：方向不变
        for k in range(2, 30):
            vx, vy, _ = vs.step((0.4, 0.2, 0.0), 0.1 * k)
        self.assertAlmostEqual(vx, 0.4, places=6)
        vx2, _, _ = vs.step((0.0, 0.0, 0.0), 3.0)  # 减速度更大
        self.assertAlmostEqual(0.4 - vx2, 0.1, places=6)

    def test_timeout_and_hard_stop(self) -> None:
        from emb_core.velocity_smoother import SmootherConfig, VelocitySmoother

        vs = VelocitySmoother(SmootherConfig(timeout_s=0.3))
        vs.reset((0.3, 0.0, 0.0))
        vs.step((0.3, 0.0, 0.0), 0.0)
        v = vs.tick(0.2)
        self.assertAlmostEqual(v[0], 0.3)  # 未超时：保持
        v = vs.tick(0.5)
        self.assertLess(v[0], 0.3)  # 超时：按减速度归零
        self.assertEqual(vs.step((0.3, 0.0, 0.0), 0.6, hard_stop=True), (0.0, 0.0, 0.0))

    def test_invalid_config(self) -> None:
        from emb_core.velocity_smoother import SmootherConfig, VelocitySmoother

        with self.assertRaises(ValueError):
            VelocitySmoother(SmootherConfig(max_decel=(0.5, 0.5, 0.5)))


class LqrTest(unittest.TestCase):
    def test_double_integrator_stabilized(self) -> None:
        from emb_core.lqr import c2d, dlqr, finite_horizon

        A, B = c2d(np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]]), 0.05)
        self.assertTrue(np.allclose(A, [[1, 0.05], [0, 1]], atol=1e-9))
        self.assertTrue(np.allclose(B, [[0.05**2 / 2], [0.05]], atol=1e-9))
        K, P = dlqr(A, B, np.eye(2), np.array([[0.1]]))
        eig = np.linalg.eigvals(A - B @ K)
        self.assertTrue(np.all(np.abs(eig) < 1.0))  # 闭环稳定
        x = np.array([1.0, 0.0])
        for _ in range(400):
            x = (A - B @ K) @ x
        self.assertLess(np.linalg.norm(x), 1e-3)
        Ks = finite_horizon(A, B, np.eye(2), np.array([[0.1]]), P, 50)
        self.assertTrue(np.allclose(Ks[0], K, atol=1e-6))  # Qf = P 时有限时域 = 无限时域


if __name__ == "__main__":
    unittest.main()
