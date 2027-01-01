"""产业级清单 1.1 / 1.6（docs/history/industrial-todo.md）：PID、底盘运动学、B 样条、TOPP、在线轨迹、DLS 逆解、分配。"""

from __future__ import annotations

import math
import unittest

import numpy as np


class ControlTest(unittest.TestCase):
    def test_pid_tracks_and_antiwindup(self) -> None:
        from emb_core.control import LowPass, Pid, RateLimiter, deadband

        pid = Pid(kp=4.0, ki=2.0, kd=0.1, u_min=-1.0, u_max=1.0)
        y, dt = 0.0, 0.01
        for _ in range(800):  # 一阶对象 ẏ = u
            y += pid.step(1.0, y, dt) * dt
        self.assertAlmostEqual(y, 1.0, delta=0.01)
        self.assertLess(abs(pid.integral), 5.0)  # 饱和期间积分没有无限增长
        lp = LowPass(0.1)
        for _ in range(100):
            v = lp.step(1.0, 0.01)
        self.assertGreater(v, 0.6)
        rl = RateLimiter(1.0)
        rl.step(0.0, 0.1)
        self.assertAlmostEqual(rl.step(5.0, 0.1), 0.1)
        self.assertEqual(deadband(0.05, 0.1), 0.0)
        self.assertAlmostEqual(deadband(-0.3, 0.1), -0.2)


class BaseKinematicsTest(unittest.TestCase):
    def test_roundtrip_and_limit(self) -> None:
        from emb_core.base_kinematics import DiffDrive, Mecanum, Omni, integrate

        for m in (Mecanum(0.05, 0.2, 0.18), Omni(0.05, 0.2)):
            w = m.inverse(0.2, -0.1, 0.5)
            self.assertTrue(np.allclose(m.forward(w), (0.2, -0.1, 0.5), atol=1e-9))
            self.assertTrue(m.feasible(0.2, -0.1, 0.5))
        d = DiffDrive(0.05, 0.3)
        self.assertTrue(
            np.allclose(d.forward(d.inverse(0.2, 0.0, 0.4)), (0.2, 0.0, 0.4), atol=1e-9)
        )
        self.assertFalse(d.feasible(0.0, 0.2, 0.0))  # 差速不能横移
        w = Mecanum(0.05, 0.2, 0.18).inverse(1.0, 0.0, 1.0)
        lim = Mecanum.limit(w, 10.0)
        self.assertAlmostEqual(float(np.max(np.abs(lim))), 10.0)
        self.assertTrue(np.allclose(lim / np.linalg.norm(lim), w / np.linalg.norm(w)))  # 方向不变
        p = (0.0, 0.0, 0.0)
        for _ in range(100):
            p = integrate(p, (0.1 * math.pi, 0.0, 0.1 * math.pi), 0.1)  # 半径 1 m 的圆，走 π 弧度
        self.assertAlmostEqual(p[0], 0.0, delta=0.01)
        self.assertAlmostEqual(p[1], 2.0, delta=0.01)


class TrajectoryTest(unittest.TestCase):
    def test_bspline_passes_endpoints_and_is_smooth(self) -> None:
        from emb_core.smoothing import fit, max_deviation

        wp = np.array([[0, 0], [1, 0], [1, 1], [2, 1], [2, 2]], float)
        sp = fit(wp, smooth=1e-4)
        self.assertTrue(np.allclose(sp.eval(0.0), wp[0], atol=1e-9))
        self.assertTrue(np.allclose(sp.eval(1.0), wp[-1], atol=1e-9))
        self.assertLess(max_deviation(wp, sp), 0.35)
        d = [
            np.linalg.norm(sp.derivative(u, 1) - sp.derivative(u + 1e-4, 1))
            for u in np.linspace(0.01, 0.98, 50)
        ]
        self.assertLess(max(d), 0.05)  # 一阶导数连续

    def test_topp_respects_limits_and_is_faster_than_naive(self) -> None:
        from emb_core.topp import parameterize

        s = np.linspace(0, 1, 100)
        path = np.column_stack([np.sin(2 * s), 0.5 * s, s**2])
        vmax, amax = np.array([1.0, 0.5, 0.8]), np.array([2.0, 1.0, 2.0])
        r = parameterize(path, vmax, amax, dt=0.005)
        self.assertTrue(np.allclose(r.q[0], path[0]) and np.allclose(r.q[-1], path[-1], atol=1e-6))
        self.assertTrue(np.all(np.abs(r.qd[2:-2]) <= vmax * 1.1))
        self.assertTrue(np.all(np.abs(r.qdd[3:-3]) <= amax * 1.4))  # 数值差分有误差
        naive = float(np.max(np.abs(path[-1] - path[0]) / vmax)) * 1.875  # 最小加加速度的保守时长
        self.assertLess(r.duration_s, naive * 1.5)

    def test_otg_reaches_moving_target_within_limits(self) -> None:
        from emb_core.otg import OnlineTrajectory

        o = OnlineTrajectory.create([0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [20.0, 20.0])
        prev_v = np.zeros(2)
        for k in range(400):
            tgt = [1.0, -0.5] if k < 150 else [0.2, 0.3]  # 中途改目标
            q = o.step(tgt, 0.01)
            self.assertTrue(np.all(np.abs(o.v) <= 1.0 + 1e-9))
            self.assertTrue(np.all(np.abs(o.v - prev_v) <= 2.0 * 0.01 + 1e-9))
            prev_v = o.v.copy()
        self.assertTrue(np.allclose(q, [0.2, 0.3], atol=1e-3))


class IkDlsTest(unittest.TestCase):
    def _chain(self):  # type: ignore[no-untyped-def]
        from emb_core.kinematics import KinematicChain

        return KinematicChain.from_dict(
            {
                "name": "t",
                "joints": [
                    {"name": "j1", "xyz_m": [0, 0, 0.1], "rpy_rad": [0, 0, 0], "axis": [0, 0, 1]},
                    {"name": "j2", "xyz_m": [0, 0, 0.05], "rpy_rad": [0, 0, 0], "axis": [0, 1, 0]},
                    {"name": "j3", "xyz_m": [0.2, 0, 0], "rpy_rad": [0, 0, 0], "axis": [0, 1, 0]},
                    {"name": "j4", "xyz_m": [0.18, 0, 0], "rpy_rad": [0, 0, 0], "axis": [0, 1, 0]},
                    {"name": "j5", "xyz_m": [0.05, 0, 0], "rpy_rad": [0, 0, 0], "axis": [1, 0, 0]},
                ],
                "tool": {"xyz_m": [0.05, 0, 0], "rpy_rad": [0, 0, 0]},
            }
        )

    def test_dls_reaches_and_multi_solution(self) -> None:
        from emb_core.ik_dls import IkOptions, solve, solve_all

        ch = self._chain()
        lo, hi = np.full(5, -2.5), np.full(5, 2.5)
        q_true = np.array([0.3, -0.4, 0.8, 0.5, 0.2])
        tgt = ch.forward(q_true)
        r = solve(ch, tgt, np.zeros(5), lo, hi)
        self.assertTrue(r.success)
        self.assertLess(r.pos_err_m, 1e-3)
        self.assertTrue(np.all(r.q >= lo) and np.all(r.q <= hi))
        r6 = solve(ch, tgt, np.zeros(5), lo, hi, IkOptions(position_only=False, restarts=16))
        self.assertLess(r6.pos_err_m, 2e-3)
        sols = solve_all(ch, tgt, lo, hi, IkOptions(position_only=True), n_seeds=12)
        self.assertGreaterEqual(len(sols), 2)  # 冗余：多组解
        unreachable = type(tgt)(np.eye(3), np.array([2.0, 0.0, 0.0]))
        self.assertFalse(solve(ch, unreachable, np.zeros(5), lo, hi, IkOptions(restarts=2)).success)


class AssignmentTest(unittest.TestCase):
    def test_hungarian_optimal_and_rectangular(self) -> None:
        import itertools

        from emb_core.assignment import hungarian

        rng = np.random.default_rng(0)
        C = rng.uniform(0, 10, (5, 5))
        pairs = hungarian(C)
        best = min(sum(C[i, p[i]] for i in range(5)) for p in itertools.permutations(range(5)))
        self.assertAlmostEqual(sum(C[i, j] for i, j in pairs), best)
        R = rng.uniform(0, 1, (3, 5))
        self.assertEqual(len(hungarian(R)), 3)
        C2 = np.array([[1.0, np.inf], [np.inf, np.inf]])
        self.assertEqual(hungarian(C2), [(0, 0)])


if __name__ == "__main__":
    unittest.main()
