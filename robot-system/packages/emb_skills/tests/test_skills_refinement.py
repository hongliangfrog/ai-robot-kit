"""核心模块精化（docs/history/refinement-todo.md）：R1 目标锁存、R2 MPPI、R4 平滑器闭环、R5 LQR、R6 JTC 停稳判定。
R3 碰撞监控的用例在 packages/emb_safety/tests/test_safety_collision_monitor.py。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.types import Pose2D


class StatefulGoalTest(unittest.TestCase):
    def test_latched_goal_rotates_only(self) -> None:
        from emb_skills.navigation import FollowerConfig, PathFollower

        f = PathFollower(FollowerConfig(goal_tolerance_m=0.04))
        f.set_path([(0.0, 0.0), (1.0, 0.0)], math.pi / 2)
        cmd, done = f.command(Pose2D(0.99, 0.0, 0.0), 0.0)  # 进入容差 → 锁存
        self.assertTrue(f.xy_latched)
        self.assertFalse(done)
        self.assertEqual((cmd.vx_m_s, cmd.vy_m_s), (0.0, 0.0))
        self.assertGreater(cmd.wz_rad_s, 0.0)
        cmd, _ = f.command(Pose2D(0.94, 0.0, 0.5), 0.1)  # 转向时滑出容差（< 解锁阈值 0.08）
        self.assertTrue(f.xy_latched)
        self.assertEqual((cmd.vx_m_s, cmd.vy_m_s), (0.0, 0.0))
        cmd, done = f.command(Pose2D(0.99, 0.0, math.pi / 2), 0.2)
        self.assertTrue(done)
        f.command(Pose2D(0.8, 0.0, 0.0), 0.3)  # 超过解锁阈值：恢复平移
        self.assertFalse(f.xy_latched)

    def test_replan_same_goal_keeps_latch_new_goal_clears(self) -> None:
        from emb_skills.navigation import PathFollower

        f = PathFollower()
        f.set_path([(0.0, 0.0), (1.0, 0.0)], 0.5)
        f.command(Pose2D(0.99, 0.0, 0.0), 0.0)
        self.assertTrue(f.xy_latched)
        f.set_path([(0.99, 0.0), (1.0, 0.0)], 0.5)  # 同一目标重规划
        self.assertTrue(f.xy_latched)
        f.set_path([(0.99, 0.0), (2.0, 0.0)], 0.5)  # 新目标
        self.assertFalse(f.xy_latched)

    def test_stateless_mode_is_old_behavior(self) -> None:
        from emb_skills.navigation import FollowerConfig, PathFollower

        f = PathFollower(FollowerConfig(stateful_goal=False))
        f.set_path([(0.0, 0.0), (1.0, 0.0)], math.pi / 2)
        f.command(Pose2D(0.99, 0.0, 0.0), 0.0)
        self.assertFalse(f.xy_latched)


class MppiRefinementTest(unittest.TestCase):
    def test_segment_projection_exact(self) -> None:
        from emb_skills.mppi import segment_projection

        P = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]])
        d, j, s = segment_projection(np.array([[1.0, 0.5], [2.5, 1.0]]), P)
        self.assertTrue(np.allclose(d, [0.5, 0.5]))
        self.assertEqual(list(j), [0, 1])
        self.assertTrue(np.allclose(s, [1.0, 3.0]))

    def test_accel_limit_on_first_command(self) -> None:
        from emb_skills.mppi import Mppi, MppiConfig

        c = MppiConfig(samples=100, horizon=15, accel_max=(0.5, 0.5, 1.0))
        mp = Mppi(c)
        cmd = mp.command((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [(0.0, 0.0), (3.0, 0.0)])
        self.assertLessEqual(abs(cmd[0]), 0.5 * c.dt + 1e-9)
        prev = cmd
        for _ in range(5):
            cmd = mp.command((0.0, 0.0, 0.0), prev, [(0.0, 0.0), (3.0, 0.0)])
            self.assertLessEqual(abs(cmd[0] - prev[0]), 0.5 * c.dt + 1e-9)
            prev = cmd
        self.assertIn("ess", mp.last_info)
        self.assertGreater(mp.last_info["ess"], 1.0)

    def test_escapes_obstacle_directly_ahead(self) -> None:
        from emb_skills.mppi import Mppi, MppiConfig, grid_cost

        master = np.zeros((60, 100), np.int32)
        master[26:34, 28:34] = 254  # 正前方 0.9 m 处的障碍（y ±0.2）
        cost = grid_cost(master, (0.0, -1.5), 0.05)
        mp = Mppi(MppiConfig(samples=300, horizon=20, seed=1))
        x, y, th = 0.5, 0.0, 0.0
        v = (0.0, 0.0, 0.0)
        for _ in range(150):
            u = mp.command((x, y, th), v, [(0.5, 0.0), (4.5, 0.0)], cost)
            if u is None:
                break
            x += (math.cos(th) * u[0] - math.sin(th) * u[1]) * 0.1
            y += (math.sin(th) * u[0] + math.cos(th) * u[1]) * 0.1
            th += u[2] * 0.1
            v = u
            self.assertLess(float(cost(np.array([x]), np.array([y]))[0]), 253)
        self.assertGreater(x, 2.0)  # 绕过障碍继续前进


class SmootherFeedbackTest(unittest.TestCase):
    def test_closed_loop_restarts_from_measured(self) -> None:
        from emb_core.velocity_smoother import SmootherConfig, VelocitySmoother

        vs = VelocitySmoother(SmootherConfig(feedback="closed_loop", max_accel=(0.5, 0.5, 1.0)))
        vs.reset((0.3, 0.0, 0.0))
        vs.step((0.3, 0.0, 0.0), 0.0)
        vx, _, _ = vs.step((0.3, 0.0, 0.0), 0.1, measured=(0.0, 0.0, 0.0))  # 实际被挡住停了
        self.assertAlmostEqual(vx, 0.05, places=6)  # 从实测 0 起斜坡
        open_ = VelocitySmoother(SmootherConfig())
        open_.reset((0.3, 0.0, 0.0))
        open_.step((0.3, 0.0, 0.0), 0.0)
        self.assertAlmostEqual(
            open_.step((0.3, 0.0, 0.0), 0.1, measured=(0.0, 0.0, 0.0))[0], 0.3
        )  # 开环：忽略
        with self.assertRaises(ValueError):
            VelocitySmoother(SmootherConfig(feedback="foo"))


class LqrRefinementTest(unittest.TestCase):
    def test_gain_interpolation_continuous(self) -> None:
        from emb_skills.lqr_tracker import LqrTracker

        tr = LqrTracker()
        k1, k2 = tr.gain(0.2249), tr.gain(0.2251)
        self.assertLess(float(np.max(np.abs(k1 - k2))), 1e-2 * float(np.max(np.abs(k1))))

    def test_monotone_match_on_self_intersecting_path(self) -> None:
        from emb_skills.lqr_tracker import LqrTracker

        # 一个 "α" 形路径：先向右，绕回来穿过起点附近再向上
        path = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0), (0.5, -0.5)]
        from emb_skills.lqr_tracker import LqrTrackerConfig

        tr = LqrTracker(LqrTrackerConfig(search_window=1))  # 每周期最多前进 1 段
        tr.command((0.4, 0.02, 0.0), (0.2, 0.0, 0.0), path)
        self.assertEqual(tr.last["seg"], 0.0)
        tr.command((0.5, 0.02, 0.0), (0.2, 0.0, 0.0), path)  # 交叉点：第 3 段更近（0 m），但不跳段
        self.assertEqual(tr.last["seg"], 0.0)
        full = LqrTracker(LqrTrackerConfig(search_window=10))
        full.command((0.5, 0.02, 0.0), (0.2, 0.0, 0.0), path)
        full.command((0.5, 0.02, 0.0), (0.2, 0.0, 0.0), path)
        self.assertEqual(full.last["seg"], 3.0)  # 对照：搜索窗口过大就会跳段
        tr.reset()
        self.assertEqual(tr._idx, 0)


class JtcStoppedTest(unittest.TestCase):
    def test_success_requires_stopped(self) -> None:
        from emb_skills.joint_traj_controller import JointTrajectoryController, JtcConfig

        c = JointTrajectoryController(
            1,
            JtcConfig(goal_tolerance=0.05, stopped_velocity_tolerance=0.05, velocity_filter_s=0.0),
        )
        c.load([0.0, 1.0], [[0.0], [1.0]])
        c.update(0.0, [0.0])
        c.update(0.98, [0.97])
        c.update(1.0, [1.02])  # 位置在容差内，但速度 2.5 rad/s（过冲中）
        self.assertFalse(c.done)
        c.update(1.02, [1.02])  # 停稳
        self.assertTrue(c.succeeded)


if __name__ == "__main__":
    unittest.main()
