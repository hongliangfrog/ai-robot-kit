"""契约 I4（contracts/system/i4/）：MCP 服务对一个**假的** robot_service 走完整个流程，秒级、不需要 MuJoCo。

假设备只用标准库起在本机空闲端口；mcp_server 以子进程（stdio JSON-RPC）运行，和 hearthd 技能网关的接法一样。
覆盖：initialize → tools/list（与 robot-tools.json 一致）→ status（不含传感器字段）→ run_task 预演 → 执行
→ 同一个 plan_id 第二次执行被拒 → 不带 plan_id 执行被拒 → 过期被拒 → stop（取消 / 急停）→ 连不上时说人话。
结束时子进程退出、端口释放。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
I4 = ROOT / "contracts" / "system" / "i4"
TOKEN = "test-token-not-secret"


class FakeRobot:
    """够用的 robot_service：/status /skills /tasks/plan /tasks DELETE /tasks/<id> /estop。"""

    def __init__(self, cancel_takes_s: float = 0.1):
        self.state = "idle"
        self.current: dict[str, Any] | None = None
        self.submitted: list[str] = []
        self.cancel_takes_s = cancel_takes_s
        self.estops = 0
        robot = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _send(self, code: int, obj: Any) -> None:
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _ok(self) -> bool:
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    self._send(401, {"error": "unauthorized"})
                    return False
                return True

            def do_GET(self) -> None:
                if not self._ok():
                    return
                if self.path == "/status":
                    self._send(
                        200,
                        {
                            "state": robot.state,
                            "fault": "",
                            "current": robot.current,
                            "queue": [],
                            "recent": [],
                            "pose": {"x_m": 1.0, "y_m": 2.0, "yaw_rad": 0.0},
                            "battery": {"soc": 0.86},
                        },
                    )
                elif self.path == "/skills":
                    self._send(
                        200,
                        {
                            "skills": [
                                {"name": "navigate_to", "description": "去某个地方"},
                                {"name": "pick", "description": "拿起物体"},
                            ]
                        },
                    )
                else:
                    self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:
                if not self._ok():
                    return
                body = json.loads(
                    self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"
                )
                if self.path == "/tasks/plan":
                    if "飞" in body["instruction"]:
                        self._send(400, {"error": "planning_failed", "detail": "我不会飞"})
                        return
                    self._send(
                        200,
                        {
                            "instruction": body["instruction"],
                            "steps": [
                                {"skill": "navigate_to", "say": "去餐桌"},
                                {"skill": "pick", "say": "拿起杯子"},
                            ],
                            "summary": "去餐桌拿杯子",
                        },
                    )
                elif self.path == "/tasks":
                    robot.submitted.append(body["instruction"])
                    robot.current = {
                        "id": f"t{len(robot.submitted):04d}",
                        "instruction": body["instruction"],
                        "status": "running",
                    }
                    robot.state = "working"
                    self._send(201, robot.current)
                elif self.path == "/estop":
                    robot.estops += 1
                    robot.state, robot.current = "fault", None
                    self._send(200, {"ok": True})
                else:
                    self._send(404, {"error": "not_found"})

            def do_DELETE(self) -> None:
                if not self._ok():
                    return

                def finish() -> None:
                    time.sleep(robot.cancel_takes_s)
                    robot.state, robot.current = "idle", None

                threading.Thread(target=finish, daemon=True).start()
                self._send(200, {"ok": True})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Mcp:
    def __init__(self, url: str, token: str = TOKEN):
        env = {**os.environ, "EMB_ROBOT_URL": url, "EMB_ROBOT_TOKEN": token}
        self.p = subprocess.Popen(
            [sys.executable, "-m", "emb_apps.mcp_server"],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.n = 0

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.n += 1
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(
            json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}})
            + "\n"
        )
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def tool(self, name: str, args: dict[str, Any] | None = None) -> tuple[dict[str, Any], bool]:
        r = self.rpc("tools/call", {"name": name, "arguments": args or {}})["result"]
        return json.loads(r["content"][0]["text"]), r["isError"]

    def close(self) -> None:
        if self.p.stdin:
            self.p.stdin.close()
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait(timeout=5)
        for f in (self.p.stdout, self.p.stderr):
            if f:
                f.close()


class McpContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.robot = FakeRobot()
        self.mcp = Mcp(f"http://127.0.0.1:{self.robot.port}")
        init = self.mcp.rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "1"},
            },
        )
        self.assertEqual(init["result"]["serverInfo"]["name"], "kiro-robot")

    def tearDown(self) -> None:
        self.mcp.close()
        self.robot.close()
        self.assertIsNotNone(self.mcp.p.returncode, "mcp_server 子进程应已退出")

    def test_tools_list_matches_contract(self) -> None:
        listed = {t["name"]: t for t in self.mcp.rpc("tools/list")["result"]["tools"]}
        want = json.loads((I4 / "robot-tools.json").read_text(encoding="utf-8"))
        self.assertEqual(set(listed), {t["name"] for t in want["tools"]})
        for t in want["tools"]:
            schema = json.loads((I4 / t["input"]).read_text(encoding="utf-8"))
            self.assertEqual(
                set(listed[t["name"]]["inputSchema"].get("properties", {})),
                set(schema.get("properties", {})),
                t["name"],
            )

    def test_status_has_no_sensor_data(self) -> None:
        s, err = self.mcp.tool("status")
        self.assertFalse(err)
        self.assertEqual(s["state"], "IDLE")
        self.assertEqual(s["battery_pct"], 86)
        for k in ("pose", "map", "image", "pointcloud", "audio"):
            self.assertNotIn(k, s)

    def test_confirm_chain(self) -> None:
        plan, err = self.mcp.tool("run_task", {"instruction": "把杯子拿到客厅", "dry_run": True})
        self.assertFalse(err)
        self.assertRegex(plan["plan_id"], r"^p-[0-9a-f]{8}$")
        self.assertEqual([s["say"] for s in plan["steps"]], ["去餐桌", "拿起杯子"])
        self.assertEqual(self.robot.submitted, [], "预演不能真的下任务")
        # 不带 plan_id 执行 → 拒
        r, err = self.mcp.tool(
            "run_task", {"instruction": "把杯子拿到客厅", "dry_run": False, "plan_id": "p-00000000"}
        )
        self.assertTrue(err)
        self.assertEqual(r["code"], "plan_required")
        # 确认后执行
        r, err = self.mcp.tool(
            "run_task",
            {"instruction": "把杯子拿到客厅", "dry_run": False, "plan_id": plan["plan_id"]},
        )
        self.assertFalse(err)
        self.assertEqual(r["status"], "queued")
        self.assertEqual(self.robot.submitted, ["把杯子拿到客厅"])
        # 同一个 plan_id 不能执行第二次
        r, err = self.mcp.tool(
            "run_task",
            {"instruction": "把杯子拿到客厅", "dry_run": False, "plan_id": plan["plan_id"]},
        )
        self.assertTrue(err)
        self.assertEqual(r["code"], "plan_required")
        self.assertEqual(len(self.robot.submitted), 1)

    def test_planning_failure_is_human_readable(self) -> None:
        r, err = self.mcp.tool("run_task", {"instruction": "飞到屋顶"})
        self.assertTrue(err)
        self.assertEqual(r["code"], "plan_invalid")
        self.assertIn("不会飞", r["message"])

    def test_extra_args_rejected(self) -> None:
        r, err = self.mcp.tool("status", {"verbose": True})
        self.assertTrue(err)
        self.assertEqual(r["code"], "bad_input")

    def test_stop_cancel_then_estop(self) -> None:
        plan, _ = self.mcp.tool("run_task", {"instruction": "去餐桌"})
        self.mcp.tool(
            "run_task", {"instruction": "去餐桌", "dry_run": False, "plan_id": plan["plan_id"]}
        )
        r, err = self.mcp.tool("stop")
        self.assertFalse(err)
        self.assertEqual(r["method"], "cancel")
        self.assertLessEqual(r["elapsed_ms"], 1000)
        # 取消很慢 → 0.8 秒后急停
        self.robot.cancel_takes_s = 5.0
        plan, _ = self.mcp.tool("run_task", {"instruction": "去餐桌"})
        self.mcp.tool(
            "run_task", {"instruction": "去餐桌", "dry_run": False, "plan_id": plan["plan_id"]}
        )
        r, _ = self.mcp.tool("stop")
        self.assertEqual(r["method"], "estop")
        self.assertLessEqual(r["elapsed_ms"], 1200)
        self.assertEqual(self.robot.estops, 1)
        # 没有任务时
        self.robot.state = "idle"
        r, _ = self.mcp.tool("stop")
        self.assertEqual(r["method"], "none")

    def test_protocol_errors(self) -> None:
        self.assertEqual(self.mcp.rpc("nope")["error"]["code"], -32601)
        self.assertEqual(self.mcp.rpc("ping")["result"], {})


class UnreachableTest(unittest.TestCase):
    def test_unreachable_and_bad_token(self) -> None:
        robot = FakeRobot()
        port = robot.port
        bad = Mcp(f"http://127.0.0.1:{port}", token="wrong")
        bad.rpc("initialize")
        r, err = bad.tool("status")
        self.assertTrue(err)
        self.assertEqual(r["code"], "unauthorized")
        bad.close()
        robot.close()
        m = Mcp(f"http://127.0.0.1:{port}")
        m.rpc("initialize")
        r, err = m.tool("status")
        self.assertTrue(err)
        self.assertEqual(r["code"], "robot_unreachable")
        self.assertIn("连不上", r["message"])
        m.close()


class PlanExpiryTest(unittest.TestCase):
    def test_expired_plan_rejected(self) -> None:
        sys.path.insert(0, str(ROOT / "packages" / "emb_apps" / "src"))
        from emb_apps.mcp_server import RobotClient, RobotTools

        robot = FakeRobot()
        now = [1000.0]
        tools = RobotTools(
            RobotClient(f"http://127.0.0.1:{robot.port}", TOKEN), clock=lambda: now[0]
        )
        plan, err = tools.call("run_task", {"instruction": "去餐桌"})
        self.assertFalse(err)
        now[0] += 601
        r, err = tools.call(
            "run_task", {"instruction": "去餐桌", "dry_run": False, "plan_id": plan["plan_id"]}
        )
        self.assertTrue(err)
        self.assertEqual(r["code"], "plan_expired")
        self.assertEqual(robot.submitted, [])
        robot.close()


if __name__ == "__main__":
    unittest.main()
