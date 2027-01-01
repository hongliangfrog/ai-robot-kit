"""产业级算法接入主链路（docs/history/industrial-todo.md §4）：导航平滑 + 恢复、机械臂 TOPP、SSM 速度钩子、预测性维护。

全部用替身（不启动仿真），验证"接上了、默认行为不变、失败时回退安全"。
"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from emb_core.types import Pose2D


class ArmTimingTest(unittest.TestCase):
    def test_topp_faster_than_min_jerk_and_default_unchanged(self) -> None:
        from emb_skills.arm_planner import MotionPlanConfig, time_parameterize, topp_parameterize

        wps = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.6, 0.3, -0.2]),
            np.array([1.0, -0.2, 0.4]),
            np.array([1.2, 0.0, 0.0]),
        ]
        mj = time_parameterize(wps, 1.0, 1 / 30)
        tp = topp_parameterize(wps, 1.0, 2.0, 1 / 30)
        # 最小加加速度只限速度，峰值加速度 ≈ 3.9 rad/s²（超过 2.0 的限值）；公平的比较是把它按加速度限值放慢：
        # 峰值加速度 ∝ 1/T²，要满足 a ≤ 2.0 需把时长放大 sqrt(peak / 2.0)
        peak_mj = float(np.max(np.abs(np.diff(mj, axis=0, n=2)))) * 30 * 30
        mj_len_ok = len(mj) * max(1.0, float(np.sqrt(peak_mj / 2.0)))
        self.assertLess(len(tp), mj_len_ok)  # 同样满足加速度限值时，TOPP 更短
        a_tp = np.abs(np.diff(tp, axis=0, n=2)) * 30 * 30
        self.assertLessEqual(float(a_tp.max()), 2.0 * 1.35)  # TOPP 满足加速度限值（差分误差 35%）
        self.assertTrue(np.allclose(tp[-1], wps[-1], atol=1e-6))
        v = np.abs(np.diff(tp, axis=0)) * 30
        self.assertLessEqual(float(v.max()), 1.1)  # 仍满足速度上限（差分误差 10%）
        self.assertEqual(MotionPlanConfig().timing, "min_jerk")  # 默认旧行为


class NavigatorHooksTest(unittest.TestCase):
    def _nav(self):  # type: ignore[no-untyped-def]
        from emb_core.clock import SimClock
        from emb_mapping.occupancy import Box2D, OccupancyGrid
        from emb_mapping.planning import GridPlanner, PlannerConfig
        from emb_skills.navigation import Navigator

        # 障碍：x 1.0~1.2，y −0.2~0.6（Box2D 为中心 + 半尺寸）
        grid = OccupancyGrid.from_boxes([Box2D(1.1, 0.2, 0.1, 0.4)], [-0.5, -1.5, 3.0, 1.5], 0.05)
        planner = GridPlanner(grid, PlannerConfig(robot_radius_m=0.2))
        state = {"pose": Pose2D(0.0, 0.0, 0.0)}
        base = SimpleNamespace(
            stop=lambda: None,
            send_velocity=lambda c: None,
            read_state=lambda: SimpleNamespace(pose=state["pose"]),
        )
        return Navigator(base, planner, lambda: state["pose"], SimClock()), state

    def test_path_hook_applied_and_failure_falls_back(self) -> None:
        nav, _ = self._nav()
        path = nav.planner.plan((0.0, 0.0), (2.5, 0.0))
        raw = [tuple(p) for p in path.waypoints_xy_m]
        self.assertEqual(nav._waypoints(path), raw)  # 没有钩子：原路径
        nav.path_hook = lambda wps: [(x, y + 0.001) for x, y in wps]
        self.assertAlmostEqual(nav._waypoints(path)[1][1], raw[1][1] + 0.001)

        def boom(wps):  # type: ignore[no-untyped-def]
            raise RuntimeError("x")

        nav.path_hook = boom
        self.assertEqual(nav._waypoints(path), raw)  # 平滑失败：回退原路径

    def test_attach_nav_quality_smooth_keeps_clear(self) -> None:
        from emb_apps.nav_awareness import attach_nav_quality

        nav, _ = self._nav()
        g = nav.planner.base  # GridPlanner 的原始地图（没有 .grid 属性）
        df = g.distance_field_m()

        def sd(xs, ys):  # type: ignore[no-untyped-def]
            ix = np.clip(
                ((np.asarray(xs) - g.origin_xy_m[0]) / g.resolution_m).astype(int),
                0,
                df.shape[1] - 1,
            )
            iy = np.clip(
                ((np.asarray(ys) - g.origin_xy_m[1]) / g.resolution_m).astype(int),
                0,
                df.shape[0] - 1,
            )
            return df[iy, ix]

        nav.static_distance = sd
        agent = SimpleNamespace(
            navigator=nav,
            session=SimpleNamespace(robot=SimpleNamespace(base=nav.base), clock=nav.clock),
            localizer=None,
        )
        out = attach_nav_quality(agent, {"smooth": True, "recovery": True})
        self.assertEqual(out, {"smooth": True, "recovery": True})
        path = nav.planner.plan((0.0, 0.0), (2.5, 0.0))
        sm = np.asarray(nav._waypoints(path))
        self.assertTrue(np.all(sd(sm[:, 0], sm[:, 1]) > 0.15))  # 平滑后仍离障碍足够远
        self.assertIsNotNone(nav.recovery)
        self.assertIn("clear_local", nav.recovery.actions)

    def test_recover_used_before_blocked(self) -> None:
        from emb_core.interfaces import SkillStatus
        from emb_skills.nav_recovery import RecoveryPolicy
        from emb_skills.navigation import NavResult

        nav, _ = self._nav()
        calls: list[str] = []
        nav.recovery = RecoveryPolicy({"wait": lambda: calls.append("wait") or True})
        res = NavResult(SkillStatus.FAILED, "", 0.0)
        self.assertTrue(nav._recover(Pose2D(0, 0, 0), Pose2D(2.5, 0.0, 0.0), res))
        self.assertEqual(res.recoveries, ["wait"])


class SsmHookTest(unittest.TestCase):
    def test_ssm_slows_for_person_not_furniture(self) -> None:
        from emb_apps.nav_awareness import attach_ssm

        angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        scan = {"r": np.full(360, np.inf)}
        nav = SimpleNamespace(
            scan=lambda: (angles, scan["r"]),
            config=SimpleNamespace(robot_radius_m=0.25),
            speed_hooks=[],
            static_distance=lambda xs, ys: np.full(np.shape(xs), 1.0),
            follower=SimpleNamespace(config=SimpleNamespace(max_linear_m_s=0.3)),
        )
        attach_ssm(SimpleNamespace(navigator=nav))
        hook = nav.speed_hooks[0]
        self.assertEqual(hook(Pose2D(0, 0, 0), 0.0), (1.0, ""))
        scan["r"][0] = 0.6  # 有人在正前方 0.35 m（边缘）
        k, why = hook(Pose2D(0, 0, 0), 0.0)
        self.assertLess(k, 1.0)
        self.assertEqual(why, "ssm")
        nav.static_distance = lambda xs, ys: np.zeros(np.shape(xs))  # 同样距离但是家具
        self.assertEqual(hook(Pose2D(0, 0, 0), 0.0), (1.0, ""))


class MaintenanceTest(unittest.TestCase):
    def test_fleet_health_monitor_from_telemetry(self) -> None:
        from emb_apps.predictive import FleetHealthMonitor

        temp = {"v": 40.0}

        class Arm:
            def telemetry(self) -> dict:
                return {"temperature_c": [temp["v"], 35.0], "voltage_v": [12.0, 12.0]}

        m = FleetHealthMonitor(period_s=3600)
        t = 0.0
        for _ in range(48):
            self.assertTrue(m.sample({"left": Arm()}, t))
            self.assertFalse(m.sample({"left": Arm()}, t + 10))  # 采样周期内不重复
            temp["v"] += 0.4
            t += 3600
        msgs = [i["message"] for i in m.issues(t)]
        self.assertTrue(any("left 臂 1 号舵机" in s for s in msgs))
        self.assertFalse(any("2 号舵机" in s for s in msgs))
        self.assertTrue(all(i["severity"] == "warning" for i in m.issues(t)))


if __name__ == "__main__":
    unittest.main()
