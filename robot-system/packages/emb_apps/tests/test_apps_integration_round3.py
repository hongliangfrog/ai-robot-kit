"""产业级接入第三轮（docs/history/industrial-todo.md §4）：DWA 局部代价地图、DLS 兜底、多子句、停止类别、机队分配。

全部用替身（不启动仿真）。
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from emb_core.types import Pose2D


class CostmapDwaTest(unittest.TestCase):
    def _agent(self):  # type: ignore[no-untyped-def]
        from emb_mapping.occupancy import Box2D, OccupancyGrid
        from emb_mapping.planning import GridPlanner, PlannerConfig

        # 障碍：x 1.0~1.2，y −0.2~0.2（Box2D 为中心 + 半尺寸）
        grid = OccupancyGrid.from_boxes([Box2D(1.1, 0.0, 0.1, 0.2)], [-1.0, -1.0, 3.0, 1.0], 0.05)
        nav = SimpleNamespace(
            planner=GridPlanner(grid, PlannerConfig(robot_radius_m=0.2)),
            scan=None,
            config=SimpleNamespace(robot_radius_m=0.2),
            local_planner=None,
            follower=SimpleNamespace(
                config=SimpleNamespace(max_linear_m_s=0.3, max_angular_rad_s=1.0)
            ),
        )
        return SimpleNamespace(navigator=nav), grid

    def test_window_outside_map_is_blocked_and_aligned(self) -> None:
        from emb_apps.nav_awareness import attach_costmap_dwa

        agent, grid = self._agent()
        out = attach_costmap_dwa(agent, {"window_m": 2.0, "social": False})
        self.assertEqual(out, {"dwa": True, "voxel": False})
        self.assertIsNotNone(agent.navigator.local_planner)
        g = agent.local_costmap["local_grid"](Pose2D(-0.8, 0.0, 0.0))  # 窗口左半部分超出地图
        ix, iy = g.world_to_cell(-1.5, 0.0)
        self.assertEqual(int(g.grid[iy, ix]), 1)  # 地图外 = 不可通行
        ix, iy = g.world_to_cell(-0.5, 0.0)
        self.assertEqual(int(g.grid[iy, ix]), 0)  # 地图内空闲
        g2 = agent.local_costmap["local_grid"](Pose2D(1.03, 0.0, 0.0))
        ix, iy = g2.world_to_cell(1.1, 0.0)
        self.assertEqual(int(g2.grid[iy, ix]), 1)  # 障碍与全局格对齐复制
        gx, gy = grid.world_to_cell(g2.origin_xy_m[0] + 0.025, g2.origin_xy_m[1] + 0.025)
        self.assertAlmostEqual(grid.origin_xy_m[0] + gx * 0.05, g2.origin_xy_m[0], places=6)

    def test_local_planner_returns_cmd_or_none(self) -> None:
        from emb_apps.nav_awareness import attach_costmap_dwa

        agent, _ = self._agent()
        attach_costmap_dwa(agent, {"window_m": 3.0, "social": False})
        lp = agent.navigator.local_planner
        self.assertIsNone(lp(Pose2D(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [(0.0, 0.0)], 0.0))  # 路径太短
        cmd = lp(Pose2D(-0.5, 0.6, 0.0), (0.0, 0.0, 0.0), [(-0.5, 0.6), (0.5, 0.6)], 0.1)
        self.assertTrue(cmd is None or (len(cmd) == 3 and cmd[0] >= -0.05))

    def test_zones_read_lazily(self) -> None:
        from emb_apps.nav_awareness import attach_costmap_dwa

        agent, _ = self._agent()
        attach_costmap_dwa(agent, {"window_m": 2.0, "social": False})
        calls: list[str] = []

        class Z:
            def rasterize(self, grid, kind):  # type: ignore[no-untyped-def]
                calls.append(kind)
                return np.zeros(grid.grid.shape, bool)

        agent.zones = Z()  # 挂载之后才加载区域
        agent.navigator.local_planner(
            Pose2D(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [(0, 0), (0.5, 0)], 0.0
        )
        self.assertIn("keepout", calls)


class ReachSeedDlsTest(unittest.TestCase):
    def test_dls_fallback_used_when_fixed_seeds_fail(self) -> None:
        from emb_skills import manipulation as m

        planner = object.__new__(m.ArmPlanner)
        planner.m = SimpleNamespace(
            n_chain=5, lower_rad=-np.ones(6) * 3, upper_rad=np.ones(6) * 3, chain=None
        )
        planner._ik = None
        fail = SimpleNamespace(success=False, q_rad=np.zeros(5), position_error_m=0.1)
        good = SimpleNamespace(success=True, q=np.full(5, 0.1))
        with (
            mock.patch.object(m, "solve_ik", return_value=fail),
            mock.patch("emb_core.ik_dls.solve", return_value=good) as dls,
        ):
            q = planner.reach_seed(np.zeros(6), np.array([0.2, 0.0, 0.1]))
        dls.assert_called_once()
        self.assertTrue(np.allclose(q[:5], 0.1))
        self.assertEqual(q[5], 0.0)  # 夹爪不变
        with (
            mock.patch.object(m, "solve_ik", return_value=fail),
            mock.patch(
                "emb_core.ik_dls.solve", return_value=SimpleNamespace(success=False, q=None)
            ),
        ):
            with self.assertRaises(m.PlanningError):
                planner.reach_seed(np.zeros(6), np.array([2.0, 0.0, 0.1]))


class ClausesTest(unittest.TestCase):
    def test_split_clauses(self) -> None:
        from emb_apps.generalist import GeneralistAgent

        me = SimpleNamespace(_CLAUSE_SPLIT=GeneralistAgent._CLAUSE_SPLIT)
        split = GeneralistAgent.split_clauses
        self.assertEqual(
            split(me, "把杯子放进碗里，再把碗放到柜台上"), ["把杯子放进碗里", "把碗放到柜台上"]
        )
        self.assertEqual(split(me, "去厨房然后拿杯子"), ["去厨房", "拿杯子"])
        self.assertEqual(split(me, "把杯子拿过来"), ["把杯子拿过来"])

    def test_order_without_symbolic_keeps_order(self) -> None:
        from emb_apps.generalist import GeneralistAgent

        me = SimpleNamespace(symbolic=None)
        its = [SimpleNamespace(verb="move"), SimpleNamespace(verb="move")]
        self.assertEqual(GeneralistAgent.order_clauses(me, its), [0, 1])  # type: ignore[arg-type]


class StopCategoryTest(unittest.TestCase):
    def test_mapping(self) -> None:
        from emb_apps.robot_service import stop_category
        from emb_safety.stop_categories import CAT0, CAT1, CAT2

        empty = SimpleNamespace(manip=SimpleNamespace(holding={"left": None}))
        full = SimpleNamespace(manip=SimpleNamespace(holding={"left": "cup_1"}))
        self.assertEqual(stop_category("safety_supervisor_lost", empty), CAT0)
        self.assertEqual(stop_category("heartbeat_lost", full), CAT1)  # 手里有东西：先受控停
        self.assertEqual(stop_category("estop_button", empty), CAT1)
        self.assertEqual(stop_category("collision_detected", empty), CAT2)
        self.assertEqual(stop_category("device_error", None), CAT2)

    def test_stop_manager_actions(self) -> None:
        from emb_apps.robot_service import make_stop_manager
        from emb_safety.stop_categories import CAT0, CAT2

        log: list[str] = []
        chain = SimpleNamespace(trigger_estop=lambda why: log.append(f"latch:{why}"))
        arm = SimpleNamespace(disable_torque=lambda: log.append("arm_off"))
        base = SimpleNamespace(
            stop=lambda: log.append("base_stop"), disable_torque=lambda: log.append("base_off")
        )
        agent = SimpleNamespace(
            session=SimpleNamespace(
                robot=SimpleNamespace(base=base, arms={"left": arm}), safety={"left": chain}
            )
        )
        sm = make_stop_manager(SimpleNamespace(agent=agent))
        sm.request(CAT2, "collision")
        self.assertEqual(log, ["base_stop", "latch:controlled_stop", "latch:hold"])
        self.assertTrue(sm.powered)
        self.assertTrue(sm.release())  # 类别 2 条件解除即可
        log.clear()
        sm.request(CAT0, "safety_supervisor")
        self.assertEqual(sorted(log), ["arm_off", "base_off"])
        self.assertFalse(sm.release())  # 类别 0 需要人工复位
        self.assertTrue(sm.release(manual_reset=True))


class FleetAssignTest(unittest.TestCase):
    def test_assign_skips_offline_fault_and_other_sites(self) -> None:
        from emb_apps.fleet_server import FleetState

        now = {"t": 1000.0}
        st = FleetState(None, "a" * 16, "b" * 8, offline_s=60, clock=lambda: now["t"])
        toks = {
            rid: st.register(rid, "1.0", "b" * 8, site=site)
            for rid, site in [("r1", "A"), ("r2", "A"), ("r3", "A"), ("r4", "B")]
        }
        hb = {"state": "idle", "battery_soc": 0.9, "queue": 0}
        st.heartbeat(toks["r1"], {**hb, "pose": {"x_m": 0.0, "y_m": 0.0}})
        st.heartbeat(toks["r2"], {**hb, "state": "fault", "pose": {"x_m": 5.0, "y_m": 0.0}})
        st.heartbeat(toks["r4"], {**hb, "pose": {"x_m": 5.0, "y_m": 0.0}})
        now["t"] += 10
        st.heartbeat(toks["r3"], {**hb, "pose": {"x_m": 5.0, "y_m": 0.0}})
        tasks = [{"id": "t1", "x": 0.5, "y": 0.0}, {"id": "t2", "x": 5.5, "y": 0.0}]
        res = st.assign(tasks, site="A")
        self.assertEqual(sorted(res["robots_considered"]), ["r1", "r3"])  # r2 故障、r4 在别的站点
        self.assertEqual(sorted(res["pairs"]), [("r1", "t1"), ("r3", "t2")])
        now["t"] += 55  # r1 离线（65 s 无心跳）
        res = st.assign(tasks, site="A", method="auction")
        self.assertEqual(res["robots_considered"], ["r3"])
        self.assertEqual(len(res["pairs"]), 1)
        self.assertEqual(len(res["unassigned"]), 1)


if __name__ == "__main__":
    unittest.main()
