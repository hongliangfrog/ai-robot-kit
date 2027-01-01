"""控制导航待办 C3 ~ C5、C7、C8、P5、P6：局部控制器、关节轨迹控制器、笛卡尔伺服、轨迹优化、多路点。"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from emb_core.interfaces import SkillStatus
from emb_core.types import Pose2D


def _simulate(ctrl, pose, path, steps=300, dt=0.05):  # type: ignore[no-untyped-def]
    x, y, th = pose
    v = (0.0, 0.0, 0.0)
    trace = []
    for _ in range(steps):
        cmd = ctrl((x, y, th), v, path)
        if cmd is None:
            break
        vx, vy, wz = cmd
        x += (math.cos(th) * vx - math.sin(th) * vy) * dt
        y += (math.sin(th) * vx + math.cos(th) * vy) * dt
        th += wz * dt
        v = cmd
        trace.append((x, y, th))
        if math.hypot(path[-1][0] - x, path[-1][1] - y) < 0.05:
            break
    return trace


class RppTest(unittest.TestCase):
    def test_reaches_goal_and_rotates_in_place(self) -> None:
        from emb_skills.rpp import RppConfig, command

        path = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.5)]
        tr = _simulate(lambda p, v, P: command(p, v, P, None, RppConfig()), (0.0, 0.0, 0.0), path)
        self.assertLess(math.hypot(tr[-1][0] - 2.0, tr[-1][1] - 0.5), 0.1)
        cmd = command((0.0, 0.0, math.pi), (0.0, 0.0, 0.0), path)  # 路径在身后：原地转
        self.assertEqual(cmd[0], 0.0)
        self.assertNotEqual(cmd[2], 0.0)

    def test_collision_ahead_returns_none(self) -> None:
        from emb_skills.rpp import command

        wall = lambda x, y: 254 if x > 0.2 else 0
        self.assertIsNone(command((0.0, 0.0, 0.0), (0.3, 0.0, 0.0), [(0.0, 0.0), (1.0, 0.0)], wall))

    def test_cost_regulation_slows(self) -> None:
        from emb_skills.rpp import command

        fast = command((0.0, 0.0, 0.0), (0.3, 0.0, 0.0), [(0.0, 0.0), (3.0, 0.0)], lambda x, y: 0)
        slow = command((0.0, 0.0, 0.0), (0.3, 0.0, 0.0), [(0.0, 0.0), (3.0, 0.0)], lambda x, y: 200)
        self.assertLess(slow[0], fast[0])


class MppiTest(unittest.TestCase):
    def test_follows_path_and_avoids_obstacle(self) -> None:
        from emb_skills.mppi import Mppi, MppiConfig, grid_cost

        master = np.zeros((60, 100), np.int32)
        master[25:35, 45:55] = 254  # 路径中间的障碍（x 2.25~2.75）
        cost = grid_cost(master, (0.0, -1.5), 0.05)
        mp = Mppi(MppiConfig(samples=200, horizon=20))
        path = [(0.5, 0.0), (4.5, 0.0)]
        tr = _simulate(
            lambda p, v, P: mp.command(p, v, P, cost), (0.5, 0.0, 0.0), path, steps=400, dt=0.1
        )
        xy = np.asarray(tr)[:, :2]
        self.assertGreater(xy[-1, 0], 1.5)  # 沿路径前进
        c = cost(xy[:, 0], xy[:, 1])
        self.assertTrue(np.all(c < 253))  # 没碰

    def test_all_blocked_returns_none(self) -> None:
        from emb_skills.mppi import Mppi, MppiConfig

        mp = Mppi(MppiConfig(samples=50, horizon=10))
        full = lambda xs, ys: np.full(xs.shape, 254.0)
        self.assertIsNone(mp.command((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [(0, 0), (1, 0)], full))


class LqrTrackerTest(unittest.TestCase):
    def test_converges_to_path(self) -> None:
        from emb_skills.lqr_tracker import LqrTracker

        tr_ = LqrTracker()
        path = [(0.0, 0.0), (4.0, 0.0)]
        tr = _simulate(lambda p, v, P: tr_.command(p, v, P), (0.0, 0.3, 0.3), path, steps=400)
        late = np.asarray(tr[len(tr) // 2 :])
        self.assertLess(float(np.max(np.abs(late[:, 1]))), 0.05)  # 横向误差收敛
        self.assertIsNone(tr_.command((0.0, 2.0, 0.0), (0, 0, 0), path))  # 离路径太远 → 交给纯追踪


class JointTrajectoryControllerTest(unittest.TestCase):
    def test_tracks_and_succeeds(self) -> None:
        from emb_skills.joint_traj_controller import JointTrajectoryController

        c = JointTrajectoryController(2)
        c.load([0.0, 1.0, 2.0], [[0, 0], [0.5, 0.2], [1.0, 0.0]])
        q = np.zeros(2)
        t = 0.0
        while not c.done and t < 5:
            q = c.update(t, q)  # 理想位置执行器
            t += 0.02
        self.assertTrue(c.succeeded)
        self.assertTrue(np.allclose(q, [1.0, 0.0], atol=1e-6))
        p, v = c.sample(c.t0 + 1.0)
        self.assertTrue(np.allclose(p, [0.5, 0.2]))

    def test_path_tolerance_aborts(self) -> None:
        from emb_skills.joint_traj_controller import JointTrajectoryController, JtcConfig

        c = JointTrajectoryController(1, JtcConfig(path_tolerance=0.1))
        c.load([0.0, 1.0], [[0.0], [1.0]])
        c.update(0.0, [0.0])
        out = c.update(0.6, [0.0])  # 卡住：参考已到 ~0.65
        self.assertEqual(c.aborted, "path_tolerance")
        self.assertEqual(float(out[0]), 0.0)  # 保持当前位置

    def test_bad_times(self) -> None:
        from emb_skills.joint_traj_controller import JointTrajectoryController

        with self.assertRaises(ValueError):
            JointTrajectoryController(1).load([0.0, 0.0], [[0.0], [1.0]])


class _PlanarChain:
    """2 连杆平面臂（测试用，满足 forward / num_joints）。"""

    num_joints = 2

    def forward(self, q):  # type: ignore[no-untyped-def]
        from emb_core.geometry import Transform

        x = math.cos(q[0]) + math.cos(q[0] + q[1])
        y = math.sin(q[0]) + math.sin(q[0] + q[1])
        return Transform(np.eye(3), np.array([x, y, 0.0]))


class ServoTest(unittest.TestCase):
    def test_moves_toward_twist_and_stops_at_singularity(self) -> None:
        from emb_skills.servo import CartesianServo, ServoConfig

        ch = _PlanarChain()
        sv = CartesianServo(
            ch,
            np.array([-3.0, -3.0]),
            np.array([3.0, 3.0]),
            ServoConfig(position_only=True, max_linear=0.2),
        )
        q = np.array([0.3, 1.2])
        p0 = ch.forward(q).translation_m
        # 平面臂的 z 方向不可达：只取 x/y（最小奇异值为 0 的 z 方向不下指令）
        sv_xy = lambda q, tw: sv.step(q, tw, 0.05)
        q1, st = sv_xy(q, (0.1, 0.0, 0.0))
        p1 = ch.forward(q1).translation_m
        self.assertGreater(p1[0] - p0[0], 0.0)
        self.assertEqual(sv.step(q, None, 0.05)[1], "timeout")

    def test_joint_limit_slows(self) -> None:
        from emb_skills.servo import CartesianServo, ServoConfig

        ch = _PlanarChain()
        sv = CartesianServo(
            ch, np.array([-3.0, -3.0]), np.array([0.32, 3.0]), ServoConfig(joint_margin=0.1)
        )
        q = np.array([0.3, 1.2])
        q1, st = sv.step(q, (-0.1, 0.1, 0.0), 0.05)
        self.assertLessEqual(q1[0], 0.32 + 1e-9)


class TrajOptTest(unittest.TestCase):
    def test_pushes_away_from_obstacle(self) -> None:
        from emb_skills.trajopt import TrajOptConfig, optimize

        obs = np.array([0.5, 0.02])

        class CC:
            def clearance(self, q):  # type: ignore[no-untyped-def]
                return float(np.linalg.norm(np.asarray(q) - obs)) - 0.05

            def segment_free(self, a, b, res):  # type: ignore[no-untyped-def]
                return all(self.clearance(a + (b - a) * t) > 0 for t in np.linspace(0, 1, 10))

        wps = [np.array([0.0, 0.1]), np.array([0.5, 0.12]), np.array([1.0, 0.1])]
        Q = optimize(
            wps, CC(), np.array([-2.0, -2.0]), np.array([2.0, 2.0]), TrajOptConfig(epsilon_m=0.1)
        )
        self.assertIsNotNone(Q)
        self.assertTrue(np.allclose(Q[0], wps[0]) and np.allclose(Q[-1], wps[-1]))  # 端点固定
        cc = CC()
        self.assertGreater(min(cc.clearance(q) for q in Q), 0.0)  # 无碰撞（否则返回 None）
        from emb_skills.trajopt import resample

        before = min(cc.clearance(q) for q in resample(wps, len(Q)))
        after = min(cc.clearance(q) for q in Q)
        self.assertGreater(after, before)  # 净空变大（推离障碍）
        L = lambda P: float(np.linalg.norm(np.diff(np.asarray(P), axis=0), axis=1).sum())
        self.assertLess(L(Q), 1.5 * L(wps))  # 绕行有限（平滑项约束）


class WaypointsTest(unittest.TestCase):
    def test_continue_on_failure_and_tasks(self) -> None:
        from emb_skills.waypoints import WaypointConfig, WaypointFollower

        outcomes = iter([SkillStatus.SUCCEEDED, SkillStatus.FAILED, SkillStatus.SUCCEEDED])
        nav = SimpleNamespace(
            go_to=lambda g: SimpleNamespace(status=next(outcomes), reason="x"),
            clock=SimpleNamespace(now_s=lambda: 0.0),
        )
        done: list[int] = []
        wf = WaypointFollower(nav, WaypointConfig(stop_on_failure=False))
        rep = wf.run(
            [Pose2D(0, 0, 0), Pose2D(1, 0, 0), Pose2D(2, 0, 0)],
            tasks={0: lambda: done.append(0) or True, 2: lambda: False},
        )
        self.assertEqual(done, [0])
        self.assertEqual(rep.missed, [1, 2])  # 1 导航失败、2 任务失败
        self.assertEqual(rep.results[2]["reason"], "task_failed")
        self.assertFalse(rep.success)

    def test_stop_on_failure(self) -> None:
        from emb_skills.waypoints import WaypointFollower

        nav = SimpleNamespace(
            go_to=lambda g: SimpleNamespace(status=SkillStatus.FAILED, reason="blocked"),
            clock=SimpleNamespace(now_s=lambda: 0.0),
        )
        rep = WaypointFollower(nav).run([Pose2D(0, 0, 0), Pose2D(1, 0, 0)])
        self.assertEqual(len(rep.results), 1)


if __name__ == "__main__":
    unittest.main()
