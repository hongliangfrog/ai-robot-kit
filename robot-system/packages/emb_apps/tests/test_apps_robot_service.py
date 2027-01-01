"""机器人常驻服务：状态机、任务队列、急停 / 复位、健康监控、HTTP API（替身智能体，不依赖仿真）。"""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from emb_core.errors import PlanningError
from emb_core.interfaces import Plan, PlanStep, SkillResult, SkillStatus
from emb_core.types import Pose2D
from emb_safety.estop import SoftwareEStop


class _Planner:
    def plan(self, text: str, ctx: Any) -> Plan:
        if "唱歌" in text:
            raise PlanningError("没有规则能解析")
        return Plan(text, (PlanStep("navigate_to", {"target": "table"}),))


class _Catalog:
    pass


class _Executor:
    from emb_task.catalog import SkillCatalog as _SC

    _planner = _Planner()
    _catalog = _SC.from_dict({"skills": {"navigate_to": {"params": {"target": {"type": "str"}}}}})


@dataclass
class _Battery:
    level: float = 0.9
    charging: bool = False

    def soc(self) -> float:
        return self.level

    def voltage(self) -> float:
        return 21.0 + 4.2 * self.level


class _Loc:
    last_score = 0.95

    def set_pose(self, p: Pose2D) -> None:
        self.p = p

    def relocalize(self, cands: Any = None) -> bool:
        return True

    def predicted(self) -> Pose2D:
        return Pose2D(0, 0, 0)


class _Nav:
    def pose(self) -> Pose2D:
        return Pose2D(1.0, 2.0, 0.5)


class _Manip:
    holding: dict[str, Any] = {"left": None, "right": None}


class _Arm:
    def read_state(self) -> Any:
        return None


class _Robot:
    arms = {"left": _Arm()}
    cameras: dict[str, Any] = {}
    base = None
    lidar = None


class _Session:
    robot = _Robot()
    safety: dict[str, Any] = {}
    base_safety = None


class _ObjMap:
    def query(self, label: Any = None) -> list[Any]:
        return []

    def forget(self, label: str) -> int:
        return 0


@dataclass
class FakeAgent:
    battery: Any = field(default_factory=_Battery)
    localizer: Any = field(default_factory=_Loc)
    navigator: Any = field(default_factory=_Nav)
    manip: Any = field(default_factory=_Manip)
    executor: Any = field(default_factory=_Executor)
    session: Any = field(default_factory=_Session)
    object_map: Any = field(default_factory=_ObjMap)
    places: dict[str, Pose2D] = field(default_factory=lambda: {"home": Pose2D(0, 0, 0)})
    log: list[str] = field(default_factory=list)
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    platform: Any = None

    def emit(self, kind: str, **f: Any) -> None:
        self.events.append((kind, f))


class _Res:
    def __init__(self, ok: bool, reason: str) -> None:
        self.success, self.reason = ok, reason


class FakeMission:
    def __init__(self, outcomes: list[bool] | None = None, duration_s: float = 0.05) -> None:
        self.outcomes = list(outcomes or [])
        self.duration_s = duration_s
        self.stats: dict[str, int] = {}
        self.ran: list[str] = []
        self.charged = 0
        self.agent: Any = None

    def run(self, text: str) -> _Res:
        self.ran.append(text)
        time.sleep(self.duration_s)
        ok = self.outcomes.pop(0) if self.outcomes else True
        return _Res(ok, "completed" if ok else "pick: grasp_missed")

    def charge(self) -> SkillResult:
        self.charged += 1
        if self.agent is not None:
            self.agent.battery.level = 0.95
        return SkillResult(SkillStatus.SUCCEEDED, "charged")


def wait_for(cond: Any, timeout: float = 3.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


class RobotServiceTest(unittest.TestCase):
    def make(
        self, outcomes: list[bool] | None = None, soc: float = 0.9, self_check: Any = None
    ) -> Any:
        from emb_apps.robot_service import RobotService

        agent = FakeAgent()
        agent.battery.level = soc
        mission = FakeMission(outcomes)
        mission.agent = agent
        svc = RobotService(
            agent, mission, SoftwareEStop(), self_check, idle_recharge_soc=0.3, health_period_s=0.05
        )
        svc.health.checks = []  # 替身设备没有健康检查
        return svc, agent, mission

    def test_boot_queue_and_results(self) -> None:
        from emb_apps.robot_service import RobotState

        svc, _, mission = self.make([True, False])
        self.assertTrue(svc.boot())
        self.assertIs(svc.state, RobotState.IDLE)
        svc.start()
        try:
            t1 = svc.submit("把方块放到碗里")
            t2 = svc.submit("把杯子放到柜台上")
            self.assertTrue(wait_for(lambda: len(svc.history) == 2))
            st = {t.id: t.status for t in svc.history}
            self.assertEqual(st, {t1.id: "succeeded", t2.id: "failed"})
            self.assertEqual(mission.ran, ["把方块放到碗里", "把杯子放到柜台上"])
            self.assertIs(svc.state, RobotState.IDLE)
        finally:
            svc.shutdown()

    def test_invalid_instruction_rejected_before_queue(self) -> None:
        svc, _, _ = self.make()
        svc.boot()
        with self.assertRaises(PlanningError):
            svc.submit("唱歌")
        self.assertEqual(len(svc.queue), 0)

    def test_self_check_failure_goes_fault(self) -> None:
        from emb_apps.robot_service import RobotState

        svc, _, _ = self.make(self_check=lambda: (False, "相机帧率 3 fps"))
        self.assertFalse(svc.boot())
        self.assertIs(svc.state, RobotState.FAULT)
        self.assertIn("相机帧率", svc.fault_reason)

    def test_estop_faults_and_reset_recovers(self) -> None:
        from emb_apps.robot_service import RobotState

        svc, _, _ = self.make()
        svc.boot()
        svc.trigger_estop("按下急停")
        self.assertIs(svc.state, RobotState.FAULT)
        self.assertTrue(svc.estop.triggered)
        self.assertTrue(svc.reset())
        self.assertIs(svc.state, RobotState.IDLE)
        self.assertFalse(svc.estop.triggered)

    def test_idle_auto_recharge(self) -> None:
        svc, agent, mission = self.make(soc=0.2)
        svc.boot()
        svc.start()
        try:
            self.assertTrue(wait_for(lambda: mission.charged == 1))
            self.assertTrue(wait_for(lambda: svc.state.value == "idle"))
            self.assertGreater(agent.battery.level, 0.9)
        finally:
            svc.shutdown()

    def test_pause_and_cancel(self) -> None:
        svc, _, mission = self.make()
        svc.boot()
        svc.pause()
        svc.start()
        try:
            t = svc.submit("把方块放到碗里")
            time.sleep(0.3)
            self.assertEqual(mission.ran, [])
            self.assertTrue(svc.cancel(t.id))
            svc.resume()
            svc.submit("把杯子放到柜台上")
            self.assertTrue(wait_for(lambda: mission.ran == ["把杯子放到柜台上"]))
        finally:
            svc.shutdown()

    def test_health_critical_faults(self) -> None:
        from emb_apps.robot_service import HealthIssue, RobotState

        svc, _, _ = self.make()
        svc.boot()
        svc.health.checks = [lambda: [HealthIssue("critical", "lidar", "超过 0.5 s 没有新扫描")]]
        svc.start()
        try:
            self.assertTrue(wait_for(lambda: svc.state is RobotState.FAULT))
            self.assertIn("lidar", svc.fault_reason)
        finally:
            svc.shutdown()


class HttpApiTest(unittest.TestCase):
    def setUp(self) -> None:
        from emb_apps.robot_service import RobotService, make_http_server

        self.agent = FakeAgent()
        self.mission = FakeMission()
        self.svc = RobotService(self.agent, self.mission, SoftwareEStop(), health_period_s=0.05)
        self.svc.health.checks = []
        self.svc.boot()
        self.svc.start()
        self.server = make_http_server(self.svc, "127.0.0.1", 0, token="s3cret")
        self.port = self.server.server_address[1]
        self.th = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.th.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.svc.shutdown()

    def call(
        self, method: str, path: str, body: Any = None, token: str = "s3cret"
    ) -> tuple[int, Any]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, method=method
        )
        req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_auth_required(self) -> None:
        code, _ = self.call("GET", "/status", token="")
        self.assertEqual(code, 401)
        code, _ = self.call("GET", "/status", token="wrong")
        self.assertEqual(code, 401)

    def test_status_task_estop_flow(self) -> None:
        code, st = self.call("GET", "/status")
        self.assertEqual((code, st["state"]), (200, "idle"))
        self.assertEqual(st["pose"], {"x_m": 1.0, "y_m": 2.0, "yaw_rad": 0.5})
        code, t = self.call("POST", "/tasks", {"instruction": "把方块放到碗里"})
        self.assertEqual(code, 201)
        self.assertTrue(wait_for(lambda: len(self.svc.history) == 1))
        code, err = self.call("POST", "/tasks", {"instruction": "唱歌"})
        self.assertEqual((code, err["error"]), (400, "planning_failed"))
        code, _ = self.call("POST", "/estop", {"reason": "测试"})
        self.assertEqual(code, 200)
        code, err = self.call("POST", "/tasks", {"instruction": "把方块放到碗里"})
        self.assertEqual(code, 409)  # 故障状态拒绝新任务
        code, r = self.call("POST", "/reset", {})
        self.assertEqual((code, r["state"]), (200, "idle"))
        code, ev = self.call("GET", "/events?n=100")
        kinds = {e["kind"] for e in ev}
        self.assertTrue({"state", "task_queued", "task_finished"} <= kinds)

    def test_console_served_without_token(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=3) as r:
            self.assertEqual(r.status, 200)
            self.assertIn("text/html", r.headers["Content-Type"])
            self.assertIn("default-src 'none'", r.headers["Content-Security-Policy"])
            html = r.read().decode("utf-8")
        self.assertIn('lang="zh-CN"', html)
        self.assertIn("/events/stream", html)

    def test_failed_task_has_explanation_and_retry(self) -> None:
        self.mission.outcomes = [False, True]
        code, t = self.call("POST", "/tasks", {"instruction": "把方块放到碗里"})
        self.assertEqual(code, 201)
        self.assertTrue(wait_for(lambda: len(self.svc.history) == 1))
        _, st = self.call("GET", "/status")
        ex = st["recent"][-1]["explanation"]
        self.assertEqual(ex["code"], "E-MAN-002")
        self.assertIn("retry", ex["actions"])
        code, t2 = self.call("POST", f"/tasks/{t['id']}/retry", {})
        self.assertEqual((code, t2["instruction"]), (201, "把方块放到碗里"))
        self.assertTrue(wait_for(lambda: len(self.svc.history) == 2))
        self.assertEqual(self.svc.history[-1].status, "succeeded")
        code, _ = self.call("POST", "/tasks/nope/retry", {})
        self.assertEqual(code, 404)

    def test_fault_explanation_in_status(self) -> None:
        self.call("POST", "/estop", {"reason": "operator_console"})
        _, st = self.call("GET", "/status")
        self.assertEqual(st["fault_explanation"]["code"], "E-SAF-001")
        self.assertIn("reset", st["fault_explanation"]["actions"])
        self.call("POST", "/reset", {})
        _, st = self.call("GET", "/status")
        self.assertIsNone(st["fault_explanation"])

    def test_errors_and_map_endpoints(self) -> None:
        code, cat = self.call("GET", "/errors")
        self.assertEqual(code, 200)
        self.assertTrue(any(c["code"] == "E-SYS-999" for c in cat))
        code, _ = self.call("GET", "/map")
        self.assertEqual(code, 404)  # 替身智能体没有地图
        code, _ = self.call("GET", "/map", token="")
        self.assertEqual(code, 401)

    def test_event_stream_pushes_events(self) -> None:
        url = f"http://127.0.0.1:{self.port}/events/stream"
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(url, timeout=3)
        self.assertEqual(cm.exception.code, 401)
        got: list[str] = []
        with urllib.request.urlopen(url + "?token=s3cret", timeout=5) as r:
            self.assertIn("text/event-stream", r.headers["Content-Type"])
            self.call("POST", "/tasks", {"instruction": "把方块放到碗里"})
            t0 = time.monotonic()
            while time.monotonic() - t0 < 4 and "event: task_finished" not in got:
                line = r.readline().decode("utf-8").strip()
                if line.startswith("event:"):
                    got.append(line)
        self.assertIn("event: status", got)
        self.assertIn("event: task_queued", got)
        self.assertIn("event: task_finished", got)

    def test_generalist_question_and_answer(self) -> None:
        from emb_apps.generalist import GeneralistResult
        from emb_task.intent import Clarification, RuleIntentParser

        class FakeGeneralist:
            def __init__(self) -> None:
                self.pending: Any = None
                self.answers: list[str] = []

            def parse(self, text: str) -> Any:
                return RuleIntentParser().parse(text)

            def handle(self, text: str) -> GeneralistResult:
                self.pending = ("intent", "object")
                opts = [
                    {"label": "红色杯子", "value": "obj_3"},
                    {"label": "红色方块", "value": "obj_1"},
                ]
                return GeneralistResult(
                    False,
                    "needs_clarification",
                    clarification=Clarification("哪一个？", opts, "object"),
                )

            def answer(self, value: str) -> GeneralistResult:
                self.answers.append(value)
                self.pending = None
                return GeneralistResult(True, "completed")

            def snapshot(self) -> list[dict[str, Any]]:
                return [{"id": "obj_3", "description": "红色杯子"}]

            class world:
                surfaces: dict[str, Any] = {}

        g = FakeGeneralist()
        self.agent.generalist = g  # type: ignore[attr-defined]
        code, err = self.call("POST", "/tasks", {"instruction": "给我唱首歌"})
        self.assertEqual((code, err["error"]), (400, "planning_failed"))
        code, t = self.call("POST", "/tasks", {"instruction": "把红色的东西放到柜台上"})
        self.assertEqual(code, 201)
        self.assertTrue(wait_for(lambda: len(self.svc.history) == 1))
        _, st = self.call("GET", "/status")
        q = st["recent"][-1]
        self.assertEqual(q["status"], "needs_input")
        self.assertEqual(q["result"]["clarification"]["options"][0]["value"], "obj_3")
        code, _ = self.call("GET", "/world")
        self.assertEqual(code, 200)
        code, a = self.call("POST", "/answer", {"value": "obj_3"})
        self.assertEqual((code, a["instruction"]), (201, "回答：obj_3"))
        self.assertTrue(wait_for(lambda: len(self.svc.history) == 2))
        self.assertEqual((self.svc.history[-1].status, g.answers), ("succeeded", ["obj_3"]))
        code, _ = self.call("POST", "/answer", {"value": "obj_3"})
        self.assertEqual(code, 400)  # 没有待回答的问题

    def test_non_local_requires_token(self) -> None:
        from emb_apps.robot_service import make_http_server

        with self.assertRaises(ValueError):
            make_http_server(self.svc, "0.0.0.0", 0, token="")


if __name__ == "__main__":
    unittest.main()
