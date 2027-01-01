"""控制导航待办 E2：导航器钩子（全局规划插件、路径有效性、指令滤波链）与 attach_control_stack 装配。替身，不启动仿真。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from emb_core.types import BaseVelocity, Pose2D


def _nav():  # type: ignore[no-untyped-def]
    from emb_core.clock import SimClock
    from emb_mapping.occupancy import Box2D, OccupancyGrid
    from emb_mapping.planning import GridPlanner, PlannerConfig
    from emb_skills.navigation import Navigator

    # 障碍：x 1.0~1.2，y −0.2~0.6（Box2D 为中心 + 半尺寸）
    grid = OccupancyGrid.from_boxes([Box2D(1.1, 0.2, 0.1, 0.4)], [-0.5, -1.5, 3.0, 1.5], 0.05)
    planner = GridPlanner(grid, PlannerConfig(robot_radius_m=0.2))
    state = {"pose": Pose2D(0.0, 0.0, 0.0)}
    sent: list[BaseVelocity] = []
    base = SimpleNamespace(
        stop=lambda: None,
        send_velocity=sent.append,
        read_state=lambda: SimpleNamespace(pose=state["pose"]),
    )
    return Navigator(base, planner, lambda: state["pose"], SimClock()), state, sent


class NavigatorPluginHooksTest(unittest.TestCase):
    def test_global_planner_used_and_falls_back(self) -> None:
        from emb_mapping.planning import PlannedPath

        nav, _, _ = _nav()
        calls: list[str] = []

        def gp(s, g, yaw):  # type: ignore[no-untyped-def]
            calls.append("gp")
            return PlannedPath((s, g), 2, 1.0, 0)

        nav.global_planner = gp
        self.assertEqual(len(nav._plan((0.0, 0.0), Pose2D(2.5, 0.0, 0.0)).waypoints_xy_m), 2)

        def boom(s, g, yaw):  # type: ignore[no-untyped-def]
            raise RuntimeError("x")

        nav.global_planner = boom
        p = nav._plan((0.0, 0.0), Pose2D(2.5, 0.0, 0.0))  # 回退栅格 A*
        self.assertGreater(len(p.waypoints_xy_m), 2)
        self.assertEqual(calls, ["gp"])

    def test_filter_chain_and_error_stops(self) -> None:
        nav, _, _ = _nav()
        resets: list[int] = []

        class Half:
            def __call__(self, cmd, pose, now):  # type: ignore[no-untyped-def]
                return BaseVelocity(cmd.vx_m_s / 2, cmd.vy_m_s / 2, cmd.wz_rad_s, now)

            def reset(self) -> None:
                resets.append(1)

        nav.cmd_filters = [Half()]
        out = nav._filter(BaseVelocity(0.4, 0.0, 0.0), Pose2D(0, 0, 0), 1.0)
        self.assertAlmostEqual(out.vx_m_s, 0.2)

        def bad(cmd, pose, now):  # type: ignore[no-untyped-def]
            raise RuntimeError("x")

        nav.cmd_filters.append(bad)
        out = nav._filter(BaseVelocity(0.4, 0.0, 0.0), Pose2D(0, 0, 0), 1.0)
        self.assertEqual((out.vx_m_s, out.vy_m_s, out.wz_rad_s), (0.0, 0.0, 0.0))
        self.assertEqual(resets, [1])


class ControlStackTest(unittest.TestCase):
    def test_attach_smoother_monitor_route(self) -> None:
        from emb_apps.nav_awareness import attach_control_stack

        nav, _, _ = _nav()
        angles = np.linspace(-np.pi, np.pi, 180, endpoint=False)
        scan = {"r": np.full(180, np.inf)}
        nav.scan = lambda: (angles, scan["r"])
        agent = SimpleNamespace(navigator=nav)
        out = attach_control_stack(
            agent,
            {
                "velocity_smoother": {
                    "max_accel": [0.5, 0.5, 1.5],
                    "max_decel": [-1.0, -1.0, -2.0],
                },
                "collision_monitor": {
                    "polygons": [
                        {
                            "name": "stop",
                            "action": "stop",
                            "box": [0.0, 0.5, -0.3, 0.3],
                            "min_points": 1,
                        }
                    ]
                },
                "global_planner": {
                    "type": "route",
                    "nodes": [{"id": "a", "x": 0.0, "y": -1.0}, {"id": "b", "x": 2.5, "y": -1.0}],
                    "edges": [{"from": "a", "to": "b", "speed_limit": 0.1}],
                },
            },
        )
        self.assertEqual(
            out, {"velocity_smoother": True, "collision_monitor": True, "global_planner": "route"}
        )
        self.assertEqual(len(nav.cmd_filters), 2)
        c0 = nav._filter(BaseVelocity(0.3, 0.0, 0.0), Pose2D(0, 0, 0), 0.0)
        c1 = nav._filter(BaseVelocity(0.3, 0.0, 0.0), Pose2D(0, 0, 0), 0.1)
        self.assertAlmostEqual(c1.vx_m_s, c0.vx_m_s + 0.05, places=6)  # 平滑器斜坡
        scan["r"][90] = 0.3  # 正前方 0.3 m
        c2 = nav._filter(BaseVelocity(0.3, 0.0, 0.0), Pose2D(0, 0, 0), 0.2)
        self.assertEqual(c2.vx_m_s, 0.0)  # 碰撞监控停车
        self.assertEqual(agent.velocity_smoother.v[0], 0.0)  # 平滑器同步
        p = nav._plan((0.0, -1.2), Pose2D(2.5, -1.2, 0.0))  # 走路网
        self.assertEqual(agent.route_planner.last.nodes, ["a", "b"])
        self.assertTrue(any(abs(y + 1.0) < 1e-9 for _, y in p.waypoints_xy_m))
        k, why = nav.speed_hooks[-1](Pose2D(1.2, -1.0, 0.0), 0.0)
        self.assertLess(k, 1.0)
        self.assertEqual(why, "route_speed_limit")

    def test_unknown_types_rejected(self) -> None:
        from emb_apps.nav_awareness import _make_controller, attach_control_stack

        nav, _, _ = _nav()
        with self.assertRaises(ValueError):
            attach_control_stack(
                SimpleNamespace(navigator=nav), {"global_planner": {"type": "foo"}}
            )
        with self.assertRaises(ValueError):
            _make_controller("foo", {}, None)

    def test_rpp_controller_through_costmap(self) -> None:
        from emb_apps.nav_awareness import attach_costmap_dwa

        nav, _, _ = _nav()
        agent = SimpleNamespace(navigator=nav)
        out = attach_costmap_dwa(agent, {"type": "rpp", "window_m": 3.0, "social": False})
        self.assertTrue(out["rpp"])
        cmd = nav.local_planner(
            Pose2D(0.0, -1.0, 0.0), (0.0, 0.0, 0.0), [(0.0, -1.0), (2.0, -1.0)], 0.0
        )
        self.assertIsNotNone(cmd)
        self.assertGreater(cmd[0], 0.0)


if __name__ == "__main__":
    unittest.main()
