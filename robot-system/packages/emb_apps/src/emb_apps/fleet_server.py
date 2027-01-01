"""最小机队服务端（产品待办 P11）：设备注册、心跳、在线状态、分批发布、告警。

`fleet.py` 定义了机器人侧报文（心跳、OTA 清单签名）；这里是服务端，标准库实现，适合几十台规模的试点
（更大规模换成正式后端，接口不变）：

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | /v1/register `{"robot_id", "version"}` | 注册（需要管理员令牌下发的**注册码**），返回设备令牌 |
| POST | /v1/heartbeat | 心跳（设备令牌），`fleet.heartbeat()` 报文 |
| GET | /v1/robots | 机队列表：在线 / 离线、版本、状态、最近错误码（管理员令牌） |
| POST | /v1/rollouts `{"version", "manifest_url", "percent"}` | 创建分批发布（管理员） |
| GET | /v1/rollouts/next?robot_id= | 机器人查询是否在本批次内（设备令牌）→ 清单地址或 204 |
| GET | /v1/alerts | 离线超时、故障、版本回滚的告警（管理员） |

- 分批：按 robot_id 哈希确定性分桶，`percent` 逐步调高（1% → 10% → 50% → 100%）；
  本批次中出现回滚 ≥ `halt_rollbacks` 台 → 自动暂停发布并告警；
- 状态持久化 JSON；设备令牌存 sha256；**必须在 TLS 后面运行**（`--tls-cert/--tls-key`，或反向代理）。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _h(tok: str) -> str:
    return hashlib.sha256(tok.encode()).hexdigest()


def bucket(robot_id: str, version: str) -> float:
    return int(hashlib.sha1(f"{version}:{robot_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


@dataclass
class RobotRecord:
    robot_id: str
    token_hash: str
    version: str = ""
    last_seen: float = 0.0
    last: dict[str, Any] = field(default_factory=dict)
    site: str = ""  # 企业待办 E4：站点（院区 / 楼宇），多租户按站点授权与发布


@dataclass
class Rollout:
    version: str
    manifest_url: str
    percent: float
    created: float = field(default_factory=time.time)
    paused: bool = False
    rollbacks: list[str] = field(default_factory=list)
    sites: list[str] = field(default_factory=list)  # 空 = 所有站点


class FleetState:
    def __init__(
        self,
        path: str | Path | None,
        admin_token: str,
        enroll_code: str,
        offline_s: float = 120.0,
        halt_rollbacks: int = 2,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if len(admin_token) < 16 or len(enroll_code) < 8:
            raise ValueError("管理员令牌至少 16 位、注册码至少 8 位")
        self.path = Path(path) if path else None
        self.admin_token = admin_token
        self.enroll_code = enroll_code
        self.offline_s = float(offline_s)
        self.halt_rollbacks = int(halt_rollbacks)
        self.clock = clock
        self.lock = threading.Lock()
        self.robots: dict[str, RobotRecord] = {}
        self.rollouts: list[Rollout] = []
        self.alerts: list[dict[str, Any]] = []
        self.site_tokens: dict[str, str] = {}  # 站点 → 站点管理员令牌
        if self.path is not None and self.path.is_file():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.robots = {k: RobotRecord(**v) for k, v in d.get("robots", {}).items()}
            self.rollouts = [Rollout(**r) for r in d.get("rollouts", [])]
            self.alerts = list(d.get("alerts", []))
        # 站点管理员令牌从环境变量读（不落盘）：EMB_FLEET_SITE_TOKENS="院区A=tokA,院区B=tokB"
        import os as _os

        for pair in _os.environ.get("EMB_FLEET_SITE_TOKENS", "").split(","):
            if "=" in pair:
                s, t = pair.split("=", 1)
                if len(t.strip()) >= 16:
                    self.site_tokens[s.strip()] = t.strip()

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "robots": {k: asdict(v) for k, v in self.robots.items()},
                    "rollouts": [asdict(r) for r in self.rollouts],
                    "alerts": self.alerts[-500:],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    def _alert(self, kind: str, **kw: Any) -> None:
        self.alerts.append({"t": round(self.clock(), 3), "kind": kind, **kw})

    # ---------------------------------------------------------------- 设备

    def register(self, robot_id: str, version: str, code: str, site: str = "") -> str:
        if not hmac.compare_digest(code.encode(), self.enroll_code.encode()):
            raise PermissionError("注册码错误")
        if not robot_id or len(robot_id) > 64:
            raise ValueError("robot_id 无效")
        if len(site) > 64:
            raise ValueError("site 过长")
        tok = secrets.token_urlsafe(32)
        with self.lock:
            self.robots[robot_id] = RobotRecord(robot_id, _h(tok), version, self.clock(), site=site)
            self.save()
        return tok

    # ---------------------------------------------------------------- 站点授权（企业待办 E4）

    def site_token_ok(self, token: str, site: str) -> bool:
        """站点管理员令牌：`site_tokens` 中登记（只能看 / 管自己的站点）；全局管理员令牌可看所有站点。"""
        if hmac.compare_digest(token.encode(), self.admin_token.encode()):
            return True
        want = self.site_tokens.get(site)
        return bool(want) and hmac.compare_digest(token.encode(), want.encode())

    def sites_for(self, token: str) -> list[str] | None:
        """None = 全部站点（全局管理员）；列表 = 该令牌可管理的站点。"""
        if hmac.compare_digest(token.encode(), self.admin_token.encode()):
            return None
        return [
            s
            for s, t in self.site_tokens.items()
            if t and hmac.compare_digest(token.encode(), t.encode())
        ]

    def device(self, token: str) -> RobotRecord:
        h = _h(token)
        for r in self.robots.values():
            if hmac.compare_digest(r.token_hash, h):
                return r
        raise PermissionError("设备令牌无效")

    def heartbeat(self, token: str, hb: Mapping[str, Any]) -> None:
        with self.lock:
            r = self.device(token)
            prev_version = r.version
            r.last_seen = self.clock()
            r.version = str(hb.get("version", r.version))
            r.last = {
                k: hb.get(k)
                for k in ("state", "fault_code", "battery_soc", "queue", "flight_records", "pose")
            }
            if hb.get("state") == "fault":
                self._alert("fault", robot_id=r.robot_id, code=hb.get("fault_code"))
            # 版本变旧 = 该机回滚了：记入当前发布
            ro = self.active_rollout()
            if ro is not None and prev_version == ro.version and r.version != ro.version:
                ro.rollbacks.append(r.robot_id)
                self._alert("rollback", robot_id=r.robot_id, version=ro.version)
                if len(ro.rollbacks) >= self.halt_rollbacks and not ro.paused:
                    ro.paused = True
                    self._alert("rollout_halted", version=ro.version, rollbacks=len(ro.rollbacks))
            self.save()

    # ---------------------------------------------------------------- 发布

    def active_rollout(self) -> Rollout | None:
        return self.rollouts[-1] if self.rollouts else None

    def create_rollout(
        self, version: str, manifest_url: str, percent: float, sites: list[str] | None = None
    ) -> Rollout:
        if not manifest_url.startswith("https://"):
            raise ValueError("清单地址必须是 https")
        if not 0 < percent <= 100:
            raise ValueError("percent 应在 (0, 100]")
        with self.lock:
            ro = self.active_rollout()
            if ro is not None and ro.version == version:
                ro.percent, ro.manifest_url = float(percent), manifest_url  # 同一版本：调整比例
                if sites is not None:
                    ro.sites = list(sites)
            else:
                ro = Rollout(version, manifest_url, float(percent), sites=list(sites or []))
                self.rollouts.append(ro)
            self.save()
            return ro

    def next_for(self, token: str) -> str | None:
        r = self.device(token)
        ro = self.active_rollout()
        if ro is None or ro.paused or r.version == ro.version:
            return None
        if ro.sites and r.site not in ro.sites:
            return None
        return ro.manifest_url if bucket(r.robot_id, ro.version) * 100 < ro.percent else None

    def assign(
        self, tasks: list[dict[str, Any]], site: str = "", method: str = "hungarian"
    ) -> dict[str, Any]:
        """产业级清单 1.7：站点内多机任务分配。机器人位置 / 电量来自最近心跳（`pose`、`battery_soc`），
        离线或故障的机器人不参与。`tasks`: [{id, x, y, required?: [...], priority?}]。"""
        from emb_task.allocation import RobotInfo, TaskInfo, assign, auction

        now = self.clock()
        robots = []
        for r in self.robots.values():
            if site and r.site != site:
                continue
            if now - r.last_seen >= self.offline_s or r.last.get("state") in ("fault", "booting"):
                continue
            pose = r.last.get("pose") or {}
            if "x_m" not in pose:
                continue
            robots.append(
                RobotInfo(
                    r.robot_id,
                    (float(pose["x_m"]), float(pose["y_m"])),
                    float(r.last.get("battery_soc") or 1.0),
                    busy_s=60.0 * float(r.last.get("queue") or 0),
                )
            )
        ts = [
            TaskInfo(
                str(t["id"]),
                (float(t["x"]), float(t["y"])),
                frozenset(t.get("required", ["navigate"])),
                int(t.get("priority", 1)),
            )
            for t in tasks
        ]
        res = (auction if method == "auction" else assign)(robots, ts)
        return {
            "pairs": res.pairs,
            "unassigned": res.unassigned,
            "total_cost": round(res.total_cost, 2),
            "robots_considered": [r.id for r in robots],
        }

    def robots_view(self, sites: list[str] | None = None) -> list[dict[str, Any]]:
        now = self.clock()
        out = []
        for r in self.robots.values():
            if sites is not None and r.site not in sites:
                continue
            online = now - r.last_seen < self.offline_s
            out.append(
                {
                    "robot_id": r.robot_id,
                    "site": r.site,
                    "version": r.version,
                    "online": online,
                    "last_seen_s": round(now - r.last_seen, 1),
                    **r.last,
                }
            )
        return sorted(out, key=lambda x: (x["site"], x["robot_id"]))

    def sweep_offline(self) -> None:
        now = self.clock()
        with self.lock:
            for r in self.robots.values():
                if (
                    r.last_seen
                    and now - r.last_seen > self.offline_s
                    and r.last.get("offline_alerted") is not True
                ):
                    r.last["offline_alerted"] = True
                    self._alert("offline", robot_id=r.robot_id)


def make_fleet_server(
    state: FleetState, host: str = "127.0.0.1", port: int = 9443, ssl_context: Any = None
) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        server_version = "emb-fleet/1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: Any = None) -> None:
            body = b"" if obj is None else json.dumps(obj, ensure_ascii=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _tok(self) -> str:
            a = self.headers.get("Authorization", "")
            return a[7:] if a.startswith("Bearer ") else ""

        def _admin(self) -> bool:
            if hmac.compare_digest(self._tok().encode(), state.admin_token.encode()):
                return True
            self._send(401, {"error": "unauthorized"})
            return False

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n > 64 * 1024:
                raise ValueError("请求体过大")
            d = json.loads((self.rfile.read(n) if n else b"{}").decode() or "{}")
            if not isinstance(d, dict):
                raise ValueError("应为 JSON 对象")
            return d

        def do_GET(self) -> None:
            u = urlparse(self.path)
            try:
                if u.path == "/v1/robots":
                    sites = state.sites_for(self._tok())
                    if sites is not None and not sites:
                        self._send(401, {"error": "unauthorized"})
                        return
                    state.sweep_offline()
                    self._send(200, state.robots_view(sites))
                elif u.path == "/v1/alerts":
                    if self._admin():
                        self._send(200, state.alerts[-200:])
                elif u.path == "/v1/rollouts/next":
                    url = state.next_for(self._tok())
                    self._send(200, {"manifest_url": url}) if url else self._send(204)
                elif u.path == "/v1/health":
                    self._send(200, {"ok": True})
                else:
                    self._send(404, {"error": "not_found"})
            except PermissionError as exc:
                self._send(401, {"error": str(exc)})

        def do_POST(self) -> None:
            p = urlparse(self.path).path
            try:
                b = self._body()
                if p == "/v1/register":
                    tok = state.register(
                        str(b.get("robot_id", "")),
                        str(b.get("version", "")),
                        str(b.get("enroll_code", "")),
                        str(b.get("site", "")),
                    )
                    self._send(201, {"device_token": tok})
                elif p == "/v1/heartbeat":
                    state.heartbeat(self._tok(), b)
                    self._send(200, {"ok": True})
                elif p == "/v1/assign":
                    site = str(b.get("site", ""))
                    if not state.site_token_ok(self._tok(), site) and not self._admin():
                        return
                    self._send(
                        200,
                        state.assign(
                            list(b.get("tasks") or []), site, str(b.get("method", "hungarian"))
                        ),
                    )
                elif p == "/v1/rollouts":
                    if self._admin():
                        ro = state.create_rollout(
                            str(b["version"]),
                            str(b["manifest_url"]),
                            float(b.get("percent", 1.0)),
                            [str(s) for s in b["sites"]] if b.get("sites") else None,
                        )
                        self._send(201, asdict(ro))
                else:
                    self._send(404, {"error": "not_found"})
            except PermissionError as exc:
                self._send(401, {"error": str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, {"error": str(exc)})

    srv = ThreadingHTTPServer((host, int(port)), H)
    srv.daemon_threads = True
    if ssl_context is not None:
        from emb_core.tls import wrap_server

        wrap_server(srv, ssl_context)
    return srv


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="最小机队服务端（试点规模）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9443)
    ap.add_argument("--state", default="fleet_state.json")
    ap.add_argument("--tls-cert", default="")
    ap.add_argument("--tls-key", default="")
    a = ap.parse_args(argv)
    admin, code = (
        os.environ.get("EMB_FLEET_ADMIN_TOKEN", ""),
        os.environ.get("EMB_FLEET_ENROLL_CODE", ""),
    )
    ctx = None
    if a.tls_cert:
        from emb_core.tls import server_context

        ctx = server_context(a.tls_cert, a.tls_key)
    elif a.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("监听非本机地址必须启用 TLS（--tls-cert / --tls-key）")
    srv = make_fleet_server(FleetState(a.state, admin, code), a.host, a.port, ctx)
    print(f"机队服务 {'https' if ctx else 'http'}://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
