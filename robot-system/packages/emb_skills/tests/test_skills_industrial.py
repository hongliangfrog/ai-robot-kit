"""产业级清单 1.1 / 1.5 / 1.6（docs/history/industrial-todo.md）：DWA、恢复行为、充电桩对准、抓取质量、底盘选位、导纳控制。"""

from __future__ import annotations

import math
import unittest

import numpy as np


class DwaRecoveryTest(unittest.TestCase):
    def test_dwa_avoids_obstacle_and_follows_path(self) -> None:
        from emb_skills.local_planner import DwaConfig, plan

        path = [(x, 0.0) for x in np.linspace(0, 3, 31)]

        def cost(x: float, y: float) -> int:
            return 254 if math.hypot(x - 0.6, y) < 0.2 else 0

        r = plan((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), path, lambda x, y: 0, DwaConfig())
        assert r is not None
        self.assertGreater(r.vx, 0.15)
        self.assertLess(abs(r.wz), 0.3)
        r2 = plan((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), path, cost, DwaConfig())
        assert r2 is not None
        self.assertTrue(all(math.hypot(x - 0.6, y) >= 0.2 for x, y, _ in r2.trajectory))
        self.assertGreater(r2.rejected, 0)
        self.assertIsNone(plan((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), path, lambda x, y: 254))

    def test_recovery_order_and_limits(self) -> None:
        from emb_skills.nav_recovery import RecoveryPolicy

        calls: list[str] = []
        acts = {
            k: (lambda k=k: calls.append(k) or True)
            for k in ("clear_local", "wait", "spin", "back_up", "clear_global")
        }
        state = {"n": 0}

        def replan() -> bool:
            state["n"] += 1
            return state["n"] >= 4

        ok, log = RecoveryPolicy(acts).recover(replan)
        self.assertTrue(ok)
        self.assertEqual(calls, ["clear_local", "clear_local", "wait", "wait"])
        ok2, log2 = RecoveryPolicy(acts).recover(lambda: False)
        self.assertFalse(ok2)
        self.assertEqual(len(log2), 8)  # 2 + 2 + 1 + 2 + 1


class DockingTest(unittest.TestCase):
    @staticmethod
    def _scan(dock_x: float, dock_y: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        """充电桩 V 形（内角 120°）在机器人系中的位置 (dock_x, dock_y)，开口朝向 yaw（指向机器人 ≈ π）。"""
        from emb_core.types import Pose2D
        from emb_mapping.sim_sensors import World

        half = math.radians(60)
        L = 0.12
        apex = np.array([dock_x, dock_y])
        segs = []
        for s in (1, -1):
            d = np.array([math.cos(yaw + s * half), math.sin(yaw + s * half)])
            end = apex + d * L
            segs.append((apex[0], apex[1], end[0], end[1]))
        w = World(np.asarray(segs))
        a = np.linspace(-math.pi, math.pi, 720, endpoint=False)
        return a, w.raycast(Pose2D(0, 0, 0), a, 2.0)

    def test_detect_and_servo(self) -> None:
        from emb_skills.docking import DockConfig, detect_v, servo

        a, r = self._scan(0.5, 0.03, math.pi + 0.05)
        d = detect_v(a, r)
        assert d is not None
        self.assertAlmostEqual(d.x, 0.5, delta=0.01)
        self.assertAlmostEqual(d.y, 0.03, delta=0.01)
        self.assertAlmostEqual(
            math.atan2(math.sin(d.yaw - math.pi), math.cos(d.yaw - math.pi)), 0.05, delta=0.05
        )
        vx, vy, wz, done = servo(d)
        self.assertFalse(done)
        self.assertGreater(vy, 0)  # 桩偏左 → 向左横移
        a, r = self._scan(DockConfig().stop_offset_m + 0.005, 0.002, math.pi)
        d2 = detect_v(a, r)
        assert d2 is not None
        self.assertTrue(servo(d2)[3])
        self.assertIsNone(detect_v(np.zeros(10), np.full(10, np.inf)))


class GraspPlacementTest(unittest.TestCase):
    def test_antipodal_on_box(self) -> None:
        from emb_skills.grasp_quality import antipodal, sample_antipodal

        self.assertGreater(
            antipodal(
                np.array([0, 0, 0.0]),
                np.array([1, 0, 0.0]),
                np.array([0.05, 0, 0.0]),
                np.array([-1, 0, 0.0]),
                0.5,
            ),
            0.4,
        )
        self.assertLess(
            antipodal(
                np.array([0, 0, 0.0]),
                np.array([0, 1, 0.0]),
                np.array([0.05, 0, 0.0]),
                np.array([-1, 0, 0.0]),
                0.3,
            ),
            0,
        )
        rng = np.random.default_rng(0)
        pts, nrm = [], []
        for _ in range(2000):  # 4 cm × 12 cm × 6 cm 盒子的表面 + 外法向
            f = rng.integers(0, 6)
            ax = f // 2
            sgn = 1 if f % 2 else -1
            size = np.array([0.04, 0.12, 0.06])
            p = rng.uniform(-0.5, 0.5, 3) * size
            p[ax] = sgn * size[ax] / 2
            n = np.zeros(3)
            n[ax] = sgn
            pts.append(p)
            nrm.append(n)
        gs = sample_antipodal(np.asarray(pts), np.asarray(nrm), n_samples=400)
        self.assertTrue(gs)
        self.assertGreater(abs(float(gs[0].axis[0])), 0.95)  # 最好的抓法：沿 4 cm 短边夹
        self.assertAlmostEqual(gs[0].width_m, 0.04, delta=0.005)

    def test_placement_stability(self) -> None:
        from emb_skills.grasp_quality import placement_stable

        sq = np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]], float)
        self.assertTrue(placement_stable(sq, np.array([0.05, 0.05]))[0])
        ok, d = placement_stable(sq, np.array([0.12, 0.05]))
        self.assertFalse(ok)
        self.assertLess(d, 0)
        self.assertFalse(
            placement_stable(sq, np.array([0.05, 0.05]), surface_tilt_rad=0.6, mu=0.5)[0]
        )

    def test_base_placement(self) -> None:
        from emb_core.kinematics import KinematicChain
        from emb_skills.base_placement import ReachabilityMap, candidates

        ch = KinematicChain.from_dict(
            {
                "name": "t",
                "joints": [
                    {"name": "j1", "xyz_m": [0, 0, 0.1], "rpy_rad": [0, 0, 0], "axis": [0, 0, 1]},
                    {"name": "j2", "xyz_m": [0, 0, 0.0], "rpy_rad": [0, 0, 0], "axis": [0, 1, 0]},
                    {"name": "j3", "xyz_m": [0.25, 0, 0], "rpy_rad": [0, 0, 0], "axis": [0, 1, 0]},
                ],
                "tool": {"xyz_m": [0.25, 0, 0], "rpy_rad": [0, 0, 0]},
            }
        )
        rm = ReachabilityMap.build(
            ch, np.array([-math.pi, -1.5, -2.5]), np.array([math.pi, 1.5, 2.5]), 6000, 0.05
        )
        T = np.eye(4)
        T[2, 3] = 0.6  # 手臂基座离地 0.6 m
        cs = candidates(np.array([2.0, 1.0, 0.75]), rm, T, lambda x, y: y < 1.3, top_k=3)
        self.assertTrue(cs)
        self.assertTrue(all(c.y < 1.3 for c in cs))
        best = cs[0]
        self.assertLess(math.hypot(best.x - 2.0, best.y - 1.0), 0.7)
        self.assertAlmostEqual(best.yaw, math.atan2(1.0 - best.y, 2.0 - best.x), delta=1e-9)


class AdmittanceTest(unittest.TestCase):
    def test_yields_to_force_and_returns(self) -> None:
        from emb_skills.impedance import AdmittanceController, force_from_torque

        c = AdmittanceController(
            stiffness=np.full(3, 200.0),
            damping=np.full(3, AdmittanceController.critically_damped(2.0, 200.0)),
        )
        for _ in range(1000):  # 2 s ≈ 20 个时间常数（ω = 10 rad/s）
            x = c.step([10.0, 0.0, 0.0], 0.002)
        # 稳态 = (F − 死区 1 N) / K：死区是扣除式的（避免 1 N 处的阶跃），不是 F / K
        self.assertAlmostEqual(float(x[0]), (10.0 - c.deadband_n) / 200.0, delta=1e-3)
        for _ in range(2000):
            x = c.step([0.0, 0.0, 0.0], 0.002)
        self.assertLess(abs(float(x[0])), 1e-3)
        big = AdmittanceController(stiffness=np.zeros(3), max_offset_m=0.02)
        for _ in range(3000):
            x = big.step([30.0, 0.0, 0.0], 0.002)
        self.assertLessEqual(float(np.linalg.norm(x)), 0.02 + 1e-9)
        still = AdmittanceController()
        self.assertTrue(
            np.allclose(still.step([0.5, 0.5, 0.0], 0.002), 0.0)
        )  # 死区内的小力（传感器噪声）不动
        J = np.array([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
        self.assertTrue(np.allclose(force_from_torque(J, [1.0, 2.0])[:2], [1.0, 1.0], atol=0.01))


if __name__ == "__main__":
    unittest.main()
