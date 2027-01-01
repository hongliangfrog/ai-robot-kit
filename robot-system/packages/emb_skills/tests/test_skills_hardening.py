"""产品级加固（docs/history/product-hardening-todo.md）：H1 取消、H2 定位丢失、H3 终点不交给局部控制器、
H4 锁存转向不被看门狗误判、H5 退让经过滤波链、H6 LQR 剩余路径延续匹配。替身底盘，不启动仿真。"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from emb_core.interfaces import SkillStatus
from emb_core.types import BaseVelocity, Pose2D


class _Base:
    """理想全向底盘：按下发速度积分位姿（仿真时钟驱动）。"""

    def __init__(self, clock) -> None:  # type: ignore[no-untyped-def]
        self.clock = clock
        self.pose = Pose2D(0.0, 0.0, 0.0)
        self.v = (0.0, 0.0, 0.0)
        self.t = clock.now_s()
        self.sent: list[BaseVelocity] = []

    def _integrate(self) -> None:
        now = self.clock.now_s()
        dt = now - self.t
        self.t = now
        vx, vy, wz = self.v
        p = self.pose
        c, s = math.cos(p.yaw_rad), math.sin(p.yaw_rad)
        self.pose = Pose2D(
            p.x_m + (c * vx - s * vy) * dt, p.y_m + (s * vx + c * vy) * dt, p.yaw_rad + wz * dt
        )

    def send_velocity(self, cmd: BaseVelocity) -> None:
        self._integrate()
        self.v = (cmd.vx_m_s, cmd.vy_m_s, cmd.wz_rad_s)
        self.sent.append(cmd)

    def stop(self) -> None:
        self._integrate()
        self.v = (0.0, 0.0, 0.0)

    def read_state(self):  # type: ignore[no-untyped-def]
        self._integrate()
        return SimpleNamespace(pose=self.pose, velocity=BaseVelocity(*self.v))


def _nav(timeout_s: float = 30.0):  # type: ignore[no-untyped-def]
    from emb_core.clock import SimClock
    from emb_mapping.occupancy import OccupancyGrid
    from emb_mapping.planning import GridPlanner, PlannerConfig
    from emb_skills.navigation import NavConfig, Navigator

    clock = SimClock()
    base = _Base(clock)
    planner = GridPlanner(
        OccupancyGrid.empty([-1.0, -1.5, 3.0, 1.5], 0.05), PlannerConfig(robot_radius_m=0.2)
    )
    nav = Navigator(
        base, planner, lambda: base.read_state().pose, clock, config=NavConfig(timeout_s=timeout_s)
    )
    return nav, base


class CancelTest(unittest.TestCase):
    def test_cancel_mid_navigation(self) -> None:
        nav, base = _nav()
        tok = SimpleNamespace(cancelled=False, reason="operator_cancel")
        nav.cancel_token = tok
        ticks = {"n": 0}

        def tick(p, now):  # type: ignore[no-untyped-def]
            ticks["n"] += 1
            if ticks["n"] == 20:
                tok.cancelled = True

        nav.on_tick = tick
        r = nav.go_to(Pose2D(2.5, 0.0, 0.0))
        self.assertEqual(r.status, SkillStatus.ABORTED)
        self.assertEqual(r.reason, "cancelled: operator_cancel")
        self.assertLess(base.pose.x_m, 2.0)
        self.assertEqual(base.v, (0.0, 0.0, 0.0))


class LocalizationLostTest(unittest.TestCase):
    def test_stops_and_times_out(self) -> None:
        nav, base = _nav()
        nav.localization_ok = lambda: False
        r = nav.go_to(Pose2D(2.5, 0.0, 0.0))
        self.assertEqual(r.reason, "localization_lost")
        self.assertLess(r.duration_s, nav.config.lost_timeout_s + 1.0)
        self.assertTrue(all((c.vx_m_s, c.vy_m_s) == (0.0, 0.0) for c in base.sent))

    def test_recovers_and_continues(self) -> None:
        nav, _ = _nav()
        state = {"n": 0}

        def ok() -> bool:
            state["n"] += 1
            return not 10 <= state["n"] < 30  # 中途丢失 1 s 后恢复

        nav.localization_ok = ok
        r = nav.go_to(Pose2D(2.0, 0.0, 0.0))
        self.assertEqual(r.status, SkillStatus.SUCCEEDED, r.reason)

    def test_guard_attached_only_when_localizer_reports_lost(self) -> None:
        from emb_apps.nav_awareness import attach_nav_quality

        nav, base = _nav()
        agent = SimpleNamespace(
            navigator=nav,
            session=SimpleNamespace(robot=SimpleNamespace(base=base), clock=nav.clock),
            localizer=SimpleNamespace(lost=True),
        )
        out = attach_nav_quality(agent, {"smooth": False, "recovery": False})
        self.assertTrue(out.get("localization_guard"))
        self.assertFalse(nav.localization_ok())
        nav2, base2 = _nav()
        agent2 = SimpleNamespace(
            navigator=nav2,
            session=SimpleNamespace(robot=SimpleNamespace(base=base2), clock=nav2.clock),
            localizer=object(),
        )
        attach_nav_quality(agent2, {"smooth": False, "recovery": False})
        self.assertIsNone(nav2.localization_ok)


class GoalAlignmentWithLocalPlannerTest(unittest.TestCase):
    def test_reaches_goal_yaw_even_with_local_planner(self) -> None:
        nav, _ = _nav()
        calls = {"n": 0}

        def lp(pose, vel, path, now):  # type: ignore[no-untyped-def]
            calls["n"] += 1
            return (0.2, 0.0, 0.0)  # 只会直行、从不对准朝向的控制器

        nav.local_planner = lp
        r = nav.go_to(Pose2D(1.5, 0.0, math.pi / 2))
        self.assertEqual(r.status, SkillStatus.SUCCEEDED, r.reason)  # 终点由纯追踪 + 原地转向负责
        self.assertLess(r.final_yaw_error_rad, 0.1)
        self.assertGreater(calls["n"], 0)  # 中途确实用了局部控制器
        self.assertEqual(r.replans, 0)  # 原地转向没有被看门狗当作卡住


class RetreatFilteredTest(unittest.TestCase):
    def test_retreat_goes_through_filters(self) -> None:
        nav, base = _nav(timeout_s=0.5)
        angles = np.linspace(-math.pi, math.pi, 72, endpoint=False)
        ranges = np.full(72, np.inf)
        ranges[36] = nav.config.robot_radius_m + 0.05  # 正前方有人贴近
        nav.scan = lambda: (angles, ranges)
        seen: list[BaseVelocity] = []

        def filt(cmd, pose, now):  # type: ignore[no-untyped-def]
            seen.append(cmd)
            return BaseVelocity(0.0, 0.0, 0.0, now)  # 碰撞监控：不许动

        nav.cmd_filters = [filt]
        nav.go_to(Pose2D(2.5, 0.0, 0.0))
        self.assertTrue(any(math.hypot(c.vx_m_s, c.vy_m_s) > 0 for c in seen))  # 退让指令进了滤波链
        self.assertTrue(all((c.vx_m_s, c.vy_m_s) == (0.0, 0.0) for c in base.sent))  # 且被拦下


class LqrSuffixTest(unittest.TestCase):
    def test_remaining_path_keeps_monotone_match(self) -> None:
        from emb_skills.lqr_tracker import LqrTracker, LqrTrackerConfig

        path = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0), (0.5, -0.5)]
        tr = LqrTracker(LqrTrackerConfig(search_window=1))
        tr.command((0.4, 0.02, 0.0), (0.2, 0.0, 0.0), path)
        # 导航器下一周期传入同一路径（纯追踪还没推进）→ 延续
        tr.command((0.5, 0.02, 0.0), (0.2, 0.0, 0.0), path)
        self.assertEqual(tr.last["seg"], 0.0)
        # 推进一段后传入剩余路径（去掉第 0 个点）：新路径的第 0 段 = 原第 1 段，不能跳到交叉的第 3 段（新索引 2）
        tr.command((1.0, 0.3, math.pi / 2), (0.2, 0.0, 0.0), path[1:])
        self.assertEqual(tr.last["seg"], 0.0)


if __name__ == "__main__":
    unittest.main()
