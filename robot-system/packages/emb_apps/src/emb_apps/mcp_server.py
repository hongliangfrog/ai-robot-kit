"""机器人 MCP 服务（契约 I4：contracts/system/i4/robot-tools.json）：把 robot_service 的 HTTP API 包成 MCP 工具，
供家里的 Hearth（hearthd 技能网关，工具名 skill_robot__<name>）调用。

    python -m emb_apps.mcp_server                 # stdio JSON-RPC 2.0（一行一条消息）
    python -m emb_apps.mcp_server --list-tools    # 打印工具清单 JSON 后退出（闸门契约检查用）

    EMB_ROBOT_URL    robot_service 地址，默认 http://127.0.0.1:8080
    EMB_ROBOT_TOKEN  robot_service 的 Bearer 令牌

工具：list_skills / status / run_task / snapshot / stop。

安全不变量「不确认就不执行」（决策 D8）由三层共同负责：手机（只有确认卡的同意路径会调执行）、
hearthd（执行必须带 plan_id 和 pending_id）、这里（只认自己预演过、未过期、未用过的 plan_id）。

隐私（决策 D14）：status 只回状态、电量、当前任务和人话说明，**不回位姿、地图、图像**——这些传感器数据不出家门。
只依赖标准库（不引入 MCP SDK）；协议兼容性由 hearthd 用官方 SDK 客户端连本服务的测试保证。
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

PROTOCOL = "2025-06-18"
VERSION = 1  # 与 robot-tools.json 的 version 一致
PLAN_TTL_S = 600.0
PLAN_TIMEOUT_S = 25.0
STOP_GRACE_S = 0.5  # 取消是协作式的（下一个技能边界才停），等太久就急停；J3 要求 1 秒内离开 WORKING

_CONTRACT = Path(__file__).resolve().parents[4] / "contracts" / "system" / "i4"

DESC = {
    "list_skills": "列出家里机器人会的技能（导航、抓取、放置……）",
    "status": "查看家里机器人的状态：空闲/忙/故障、电量、正在做的事。不含位置坐标、地图和图像",
    "run_task": "让家里的机器人做一件事。先用 dry_run=true 预演，拿到 plan_id 和步骤给主人确认；主人同意后带 plan_id、dry_run=false 执行",
    "snapshot": "让机器人拍一张照片并描述（照片不出家门；当前版本未开放）",
    "stop": "立即让机器人停下（先取消当前任务，0.5 秒内没停就急停）",
}


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _schema(name: str) -> dict[str, Any]:
    f = _CONTRACT / f"{name}.input.schema.json"
    if f.exists():
        s = json.loads(f.read_text(encoding="utf-8"))
        return {k: v for k, v in s.items() if k not in ("$schema", "$id", "title")}
    return {"type": "object", "properties": {}, "additionalProperties": False}


def tool_list() -> list[dict[str, Any]]:
    return [{"name": n, "description": d, "inputSchema": _schema(n)} for n, d in DESC.items()]


class RobotClient:
    def __init__(self, base: str, token: str, timeout_s: float = 5.0):
        self.base = base.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s

    def call(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        req = urllib.request.Request(
            self.base + path,
            method=method,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            data=json.dumps(body).encode() if body is not None else None,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as r:
                raw = r.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                err = json.loads(e.read() or b"{}")
                detail = str(err.get("detail") or err.get("reason") or err.get("error") or "")
            except Exception:
                pass
            if e.code in (401, 403):
                raise ToolError(
                    "unauthorized", "家里的 Hearth 没有机器人的访问权限（令牌不对），请检查配置"
                ) from e
            if e.code == 409:
                raise ToolError("busy", detail or "机器人正忙，等它做完再说") from e
            if e.code == 400:
                raise ToolError("plan_invalid", detail or "机器人听不懂这件事，换个说法试试") from e
            raise ToolError("fault", detail or f"机器人服务出错（HTTP {e.code}）") from e
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            raise ToolError(
                "robot_unreachable", "家里的机器人现在连不上，可能没开机或不在家里网络里"
            ) from e


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _explanation(t: dict[str, Any]) -> str:
    e = t.get("explanation")
    if isinstance(e, dict):
        return "；".join(str(e[k]) for k in ("message", "action") if e.get(k))
    return str(e or t.get("reason") or "")


def _task_view(t: dict[str, Any] | None) -> dict[str, Any] | None:
    if not t:
        return None
    out = {"id": t.get("id"), "status": t.get("status"), "instruction": t.get("instruction")}
    if t.get("status") == "failed":
        out["explanation"] = _explanation(t) or "没做成"
    return out


class RobotTools:
    """工具实现。clock 可注入（测试 plan 过期）。"""

    def __init__(self, client: RobotClient, clock: Callable[[], float] = time.time):
        self.client = client
        self.clock = clock
        self.plans: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------- 工具
    def list_skills(self, _a: dict[str, Any]) -> dict[str, Any]:
        r = self.client.call("GET", "/skills")
        return {
            "skills": [
                {"name": s["name"], "description": str(s.get("description", ""))[:200]}
                for s in r.get("skills", [])
            ]
        }

    def status(self, a: dict[str, Any]) -> dict[str, Any]:
        s = self.client.call("GET", "/status")
        bat = s.get("battery") or {}
        soc = bat.get("soc") if isinstance(bat, dict) else None
        out: dict[str, Any] = {
            "state": "FAULT"
            if s.get("fault") and str(s.get("state")) == "fault"
            else str(s.get("state", "booting")).upper(),
            "battery_pct": round(float(soc) * 100) if isinstance(soc, (int, float)) else None,
            "place": None,
            "current_task": _task_view(s.get("current")),
            "task": None,
        }
        if s.get("fault_explanation"):
            out["fault"] = _explanation({"explanation": s["fault_explanation"]})
        tid = a.get("task_id")
        if tid:
            pool = (
                ([s.get("current")] if s.get("current") else [])
                + list(s.get("queue") or [])
                + list(s.get("recent") or [])
            )
            out["task"] = _task_view(next((t for t in pool if t and t.get("id") == tid), None))
        return out

    def run_task(self, a: dict[str, Any]) -> dict[str, Any]:
        instruction = str(a.get("instruction", "")).strip()
        if not instruction:
            raise ToolError("bad_input", "要让机器人做什么？")
        if a.get("dry_run", True):
            body = {"instruction": instruction}
            if a.get("context"):
                body["context"] = str(a["context"])[:500]
            # 规则不认识的说法要问家里的本地大模型（几秒），预演单独放宽；hearthd 技能调用上限 30 s
            p = self.client.call("POST", "/tasks/plan", body, timeout_s=PLAN_TIMEOUT_S)
            pid = "p-" + secrets.token_hex(4)
            exp = self.clock() + PLAN_TTL_S
            with self._lock:
                self._gc()
                self.plans[pid] = {"instruction": p.get("instruction", instruction), "expires": exp}
            steps = [{"skill": st["skill"], "say": st["say"]} for st in p.get("steps", [])][
                :20
            ] or [{"skill": "task", "say": instruction}]
            return {
                "plan_id": pid,
                "instruction": p.get("instruction", instruction),
                "steps": steps,
                "summary": str(p.get("summary") or "，".join(st["say"] for st in steps))[:80],
                "expires_at": _iso(exp),
            }
        pid = str(a.get("plan_id") or "")
        with self._lock:
            plan = self.plans.pop(pid, None) if pid else None
        if plan is None:
            raise ToolError(
                "plan_required", "要先预演、主人确认后才能执行（这个计划不存在或已经执行过）"
            )
        if plan["expires"] < self.clock():
            raise ToolError("plan_expired", "确认等太久了，计划已过期，请再说一次")
        t = self.client.call("POST", "/tasks", {"instruction": plan["instruction"]})
        return {"task_id": str(t.get("id") or t.get("task", {}).get("id")), "status": "queued"}

    def snapshot(self, _a: dict[str, Any]) -> dict[str, Any]:
        return {"available": False, "code": "not_supported"}

    def stop(self, _a: dict[str, Any]) -> dict[str, Any]:
        t0 = self.clock()
        s = self.client.call("GET", "/status")
        cur = s.get("current")
        queued = [q.get("id") for q in s.get("queue") or [] if q.get("id")]
        for q in queued:
            try:
                self.client.call("DELETE", f"/tasks/{q}")
            except ToolError:
                pass
        if not cur:
            return {
                "stopped": True,
                "method": "none" if not queued else "cancel",
                "elapsed_ms": int((self.clock() - t0) * 1000),
            }
        self.client.call("DELETE", f"/tasks/{cur['id']}")
        while self.clock() - t0 < STOP_GRACE_S:
            st = self.client.call("GET", "/status")
            if not st.get("current") or st.get("state") != "working":
                return {
                    "stopped": True,
                    "method": "cancel",
                    "elapsed_ms": int((self.clock() - t0) * 1000),
                }
            time.sleep(0.05)
        self.client.call("POST", "/estop", {})
        return {"stopped": True, "method": "estop", "elapsed_ms": int((self.clock() - t0) * 1000)}

    def _gc(self) -> None:
        now = self.clock()
        for k in [k for k, v in self.plans.items() if v["expires"] < now - PLAN_TTL_S]:
            del self.plans[k]

    # ---------------------------------------------------------- 分发
    def call(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        fn = getattr(self, name, None) if name in DESC else None
        if fn is None:
            return {"code": "bad_input", "message": f"没有这个工具：{name}"}, True
        allowed = set(_schema(name).get("properties", {}))
        extra = set(args) - allowed
        if extra:
            return {"code": "bad_input", "message": f"不认识的参数：{sorted(extra)}"}, True
        try:
            return fn(args), False
        except ToolError as e:
            return {"code": e.code, "message": e.message}, True


def handle(tools: RobotTools, msg: dict[str, Any]) -> dict[str, Any] | None:
    """处理一条 JSON-RPC 消息；通知（没有 id）返回 None。"""
    mid = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    def ok(result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    if mid is None:
        return None
    if method == "initialize":
        return ok(
            {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "kiro-robot", "version": str(VERSION)},
            }
        )
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": tool_list()})
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "error": {"code": -32602, "message": "arguments 必须是对象"},
            }
        data, is_err = tools.call(str(name), args)
        res: dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
            "isError": is_err,
        }
        if not is_err:
            res["structuredContent"] = data
        return ok(res)
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"未知方法 {method}"}}


def serve(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    client = RobotClient(
        os.environ.get("EMB_ROBOT_URL", "http://127.0.0.1:8080"),
        os.environ.get("EMB_ROBOT_TOKEN", ""),
    )
    tools = RobotTools(client)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            out: dict[str, Any] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "JSON 解析失败"},
            }
        else:
            out = (
                handle(tools, msg)
                if isinstance(msg, dict)
                else {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "无效请求"},
                }
            )
        if out is not None:
            stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            stdout.flush()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--list-tools" in argv:
        print(json.dumps({"version": VERSION, "tools": tool_list()}, ensure_ascii=False))
        return 0
    serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
