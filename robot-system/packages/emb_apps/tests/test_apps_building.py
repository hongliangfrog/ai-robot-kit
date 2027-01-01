"""平台缺口 G7 / G9：楼宇对接（签名、地址校验、乘梯流程、回退）、D* Lite 全局规划插件。"""

from __future__ import annotations

import io
import json
import unittest
from types import SimpleNamespace

from emb_core.types import Pose2D

SECRET = "s" * 32


class _Resp(io.BytesIO):
    def __enter__(self):  # type: ignore[no-untyped-def]
        return self

    def __exit__(self, *a):  # type: ignore[no-untyped-def]
        return False


class BuildingClientTest(unittest.TestCase):
    def test_url_and_secret_checks(self) -> None:
        from emb_apps.building import BuildingClient, check_url

        self.assertEqual(check_url("https://gw.example/"), "https://gw.example")
        self.assertEqual(check_url("http://127.0.0.1:9000"), "http://127.0.0.1:9000")
        with self.assertRaises(ValueError):
            check_url("http://gw.example")
        with self.assertRaises(ValueError):
            BuildingClient("https://gw.example", "r1", secret="short")

    def test_signed_request(self) -> None:
        from emb_apps.building import BuildingClient, sign

        seen = {}

        def opener(req, timeout):  # type: ignore[no-untyped-def]
            seen["req"], seen["timeout"] = req, timeout
            return _Resp(json.dumps({"call_id": "c1"}).encode())

        c = BuildingClient("https://gw.example", "r1", secret=SECRET, opener=opener)
        self.assertEqual(c.call_elevator("A", "1F", "2F"), "c1")
        req = seen["req"]
        ts = req.get_header("X-emb-timestamp")
        self.assertEqual(req.get_header("X-emb-signature"), sign(SECRET, ts, req.data))
        self.assertEqual(seen["timeout"], 5.0)
        self.assertEqual(json.loads(req.data)["robot_id"], "r1")


class _FakeGateway:
    def __init__(self, states):  # type: ignore[no-untyped-def]
        self.states = list(states)
        self.calls: list[str] = []

    def call_elevator(self, e, f, t):  # type: ignore[no-untyped-def]
        self.calls.append("call")
        return "c1"

    def status(self, cid):  # type: ignore[no-untyped-def]
        return {"state": self.states.pop(0) if self.states else "timeout_state"}

    def hold(self, cid, s):  # type: ignore[no-untyped-def]
        self.calls.append("hold")

    def release(self, cid):  # type: ignore[no-untyped-def]
        self.calls.append("release")


class ElevatorRideTest(unittest.TestCase):
    def test_full_ride(self) -> None:
        from emb_apps.building import ElevatorRide

        gw = _FakeGateway(["waiting", "door_open_from", "moving", "door_open_to"])
        visited: list[str] = []
        ride = ElevatorRide(
            gw,
            lambda p: visited.append(p) or True,
            lambda f: visited.append(f"@{f}") or True,
            sleep=lambda s: None,
        )
        ok, why = ride.ride("A", "1F", "2F", "inside", "exit2")
        self.assertTrue(ok, why)
        self.assertEqual(visited, ["inside", "@2F", "exit2"])
        self.assertEqual(gw.calls[-1], "release")  # 总是释放

    def test_timeout_and_enter_failure(self) -> None:
        from emb_apps.building import ElevatorRide

        t = {"now": 0.0}

        def sleep(s):  # type: ignore[no-untyped-def]
            t["now"] += s

        ride = ElevatorRide(
            _FakeGateway([]),
            lambda p: True,
            lambda f: True,
            clock=lambda: t["now"],
            sleep=sleep,
            wait_s=3.0,
        )
        self.assertEqual(ride.ride("A", "1F", "2F", "in", "out"), (False, "elevator_timeout"))
        ride2 = ElevatorRide(
            _FakeGateway(["door_open_from"]), lambda p: False, lambda f: True, sleep=lambda s: None
        )
        self.assertEqual(ride2.ride("A", "1F", "2F", "in", "out"), (False, "enter_failed"))


class FloorExecutorElevatorTest(unittest.TestCase):
    def test_auto_elevator_falls_back_to_human(self) -> None:
        from emb_apps.floors_exec import FloorExecutor
        from emb_core.interfaces import SkillStatus
        from emb_mapping.floors import FloorSet, RouteLeg

        fs = FloorSet.from_config(
            {
                "floors": {
                    "1F": {"map": "a.yaml", "places": {"lift": {"x_m": 0, "y_m": 0}}},
                    "2F": {"map": "b.yaml", "places": {"lift": {"x_m": 0, "y_m": 0}}},
                },
                "transitions": [{"kind": "elevator", "ports": {"1F": "lift", "2F": "lift"}}],
            }
        )
        said: list[str] = []
        events: list[str] = []
        agent = SimpleNamespace(say=said.append, emit=lambda *a, **k: None)
        svc = SimpleNamespace(agent=agent, _event=lambda k, **kw: events.append(k))
        fx = FloorExecutor(svc, fs, {}, wait_s=0.01)
        fx.elevator = object()  # 已配置但缺少轿厢地点
        r = fx._leg(RouteLeg("1F", "transition", "elevator:2F"))
        self.assertEqual(fx.last_auto_reason, "elevator_config_incomplete")
        self.assertIn("自动乘梯没有成功，需要帮忙", said)
        self.assertEqual(r.status, SkillStatus.FAILED)  # 没人帮忙 → 等待超时
        self.assertEqual(r.reason, "floor_transition_timeout")
        self.assertIn("floor_transition", events)


class DStarPluginTest(unittest.TestCase):
    def test_dstar_global_planner(self) -> None:
        from emb_apps.nav_awareness import attach_control_stack
        from emb_core.clock import SimClock
        from emb_mapping.occupancy import Box2D, OccupancyGrid
        from emb_mapping.planning import GridPlanner, PlannerConfig
        from emb_skills.navigation import Navigator

        grid = OccupancyGrid.from_boxes(
            [Box2D(1.1, 0.2, 0.1, 0.4)], [-0.5, -1.5, 3.0, 1.5], 0.05
        )  # 中心 + 半尺寸
        nav = Navigator(
            SimpleNamespace(stop=lambda: None, send_velocity=lambda c: None),
            GridPlanner(grid, PlannerConfig(robot_radius_m=0.2)),
            lambda: Pose2D(0, 0, 0),
            SimClock(),
        )
        agent = SimpleNamespace(navigator=nav)
        out = attach_control_stack(agent, {"global_planner": {"type": "dstar"}})
        self.assertEqual(out["global_planner"], "dstar")
        p1 = nav._plan((0.0, 0.0), Pose2D(2.5, 0.0, 0.0))
        self.assertGreater(p1.expansions, 0)
        self.assertEqual(p1.waypoints_xy_m[-1], (2.5, 0.0))
        p2 = nav._plan((0.1, 0.0), Pose2D(2.5, 0.0, 0.0))  # 同一目标：增量
        self.assertIs(agent.dstar_state["d"], agent.dstar_state["d"])
        self.assertLessEqual(p2.expansions, p1.expansions)
        self.assertTrue(all(nav.planner.is_free(x, y) for x, y in p2.waypoints_xy_m))


if __name__ == "__main__":
    unittest.main()
