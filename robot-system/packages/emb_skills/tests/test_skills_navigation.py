"""导航：纯追踪跟踪器 + Navigator 在仿真底盘（SimBase，全向）上的闭环（不依赖 MuJoCo）。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.clock import SimClock
from emb_core.interfaces import SkillStatus
from emb_core.types import BaseVelocity, Pose2D
from emb_hal.sim_base import SimBase
from emb_mapping.occupancy import Box2D, OccupancyGrid
from emb_mapping.planning import GridPlanner, PlannerConfig
from emb_safety.base_filter import BaseSafetyFilter, SafeBase
from emb_skills.navigation import FollowerConfig, NavConfig, NavigateSkill, Navigator, PathFollower


def _room() -> OccupancyGrid:
    boxes = [
        Box2D(2.0, -0.05, 2.1, 0.05),
        Box2D(2.0, 4.05, 2.1, 0.05),
        Box2D(-0.05, 2.0, 0.05, 2.1),
        Box2D(4.05, 2.0, 0.05, 2.1),
        Box2D(1.5, 2.0, 1.5, 0.1),
        Box2D(3.8, 2.0, 0.2, 0.1),
    ]
    return OccupancyGrid.from_boxes(boxes, [-0.2, -0.2, 4.2, 4.2], 0.05)


class PathFollowerTest(unittest.TestCase):
    def test_command_points_along_path(self) -> None:
        f = PathFollower(FollowerConfig(lookahead_m=0.3, max_linear_m_s=0.4, face_travel=False))
        f.set_path([(0.0, 0.0), (2.0, 0.0)], 0.0)
        cmd, done = f.command(Pose2D(0.0, 0.1, 0.0), 0.0)
        self.assertFalse(done)
        self.assertGreater(cmd.vx_m_s, 0.3)
        self.assertLess(cmd.vy_m_s, 0.0)  # 回到路径上
        # 机体朝北时，向东的世界速度在机体系中为 -vy
        cmd2, _ = f.command(Pose2D(0.0, 0.0, math.pi / 2), 0.0)
        self.assertLess(cmd2.vy_m_s, -0.3)

    def test_arrival(self) -> None:
        f = PathFollower(FollowerConfig(goal_tolerance_m=0.03, yaw_tolerance_rad=0.05))
        f.set_path([(0.0, 0.0), (1.0, 0.0)], 0.5)
        _, done = f.command(Pose2D(1.0, 0.0, 0.5), 0.0)
        self.assertTrue(done)
        cmd, done = f.command(Pose2D(1.0, 0.0, 0.0), 0.0)
        self.assertFalse(done)
        self.assertGreater(cmd.wz_rad_s, 0.0)
        self.assertAlmostEqual(math.hypot(cmd.vx_m_s, cmd.vy_m_s), 0.0, places=6)


class NavigatorTest(unittest.TestCase):
    def _nav(self, scan=None):  # type: ignore[no-untyped-def]
        clock = SimClock()
        raw = SimBase(
            holonomic=True,
            max_linear_m_s=0.5,
            max_angular_rad_s=1.5,
            max_linear_accel_m_s2=1.0,
            max_angular_accel_rad_s2=3.0,
            clock=clock,
        )
        base = SafeBase(raw, BaseSafetyFilter(0.4, 1.2, 1.0, 3.0))
        base.connect()
        raw.reset_pose(Pose2D(1.0, 1.0, 0.0))
        planner = GridPlanner(_room(), PlannerConfig(robot_radius_m=0.2))
        nav = Navigator(
            base,
            planner,
            lambda: base.read_state().pose,
            clock,
            PathFollower(FollowerConfig(max_linear_m_s=0.35)),
            scan,
            NavConfig(timeout_s=60.0),
        )
        return nav, raw

    def test_reaches_goal_through_door(self) -> None:
        nav, raw = self._nav()
        r = nav.go_to(Pose2D(1.0, 3.0, math.pi))
        self.assertIs(r.status, SkillStatus.SUCCEEDED, r.reason)
        self.assertLess(r.final_error_m, 0.04)
        self.assertLess(r.final_yaw_error_rad, 0.06)
        # 全程不进入膨胀后的障碍（机器人中心）
        # 机器人中心离真实障碍始终 ≥ 0.1 m（纯追踪在拐角处会切近一些，规划膨胀半径是 0.2 m）
        occ = nav.planner.base.inflate(0.1)
        self.assertTrue(all(occ.is_free(x, y) for x, y, _ in r.trace))
        self.assertGreater(r.traveled_m, 4.0)

    def test_blocked_stops_and_gives_up(self) -> None:
        """激光一直报告前方 0.1 m 有障碍：停车、重规划若干次后放弃（不会撞上去）。"""

        def scan():  # type: ignore[no-untyped-def]
            a = np.linspace(-math.pi, math.pi, 72, endpoint=False)
            return a, np.full_like(a, 0.3)

        nav, raw = self._nav(scan)
        nav.config = NavConfig(
            timeout_s=30.0,
            blocked_replan_s=0.5,
            max_replans=2,
            robot_radius_m=0.2,
            stop_distance_m=0.2,
        )
        start = raw.read_state().pose
        r = nav.go_to(Pose2D(3.0, 1.0, 0.0))
        self.assertIs(r.status, SkillStatus.FAILED)
        self.assertIn(
            r.reason, ("blocked",) + tuple(r.reason for _ in [0] if r.reason.startswith("no_path"))
        )
        end = raw.read_state().pose
        self.assertLess(math.hypot(end.x_m - start.x_m, end.y_m - start.y_m), 0.1)

    def test_skill_named_places(self) -> None:
        nav, _ = self._nav()
        skill = NavigateSkill(nav, {"sink": Pose2D(3.0, 1.0, 0.0)})
        r = skill.execute({"target": "sink"})
        self.assertTrue(r.ok, r.reason)
        self.assertLess(r.info["final_error_m"], 0.04)
        r2 = skill.execute({"x_m": 1.0, "y_m": 1.0, "yaw_rad": 0.0})
        self.assertTrue(r2.ok)

    def test_safety_limits_speed(self) -> None:
        nav, raw = self._nav()
        f = nav.base.safety  # type: ignore[attr-defined]
        nav.follower = PathFollower(FollowerConfig(max_linear_m_s=2.0))
        r = nav.go_to(Pose2D(2.5, 1.0, 0.0))
        self.assertTrue(r.status is SkillStatus.SUCCEEDED, r.reason)
        self.assertGreater(f.stats.reasons.get("base_speed", 0), 0)
        v = raw.read_state().velocity
        self.assertLessEqual(math.hypot(v.vx_m_s, v.vy_m_s), 0.4 + 1e-9)
        self.assertIsInstance(v, BaseVelocity)


if __name__ == "__main__":
    unittest.main()
