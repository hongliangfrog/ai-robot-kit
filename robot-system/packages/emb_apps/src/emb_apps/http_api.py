"""机器人服务的 HTTP API（从 `robot_service` 拆出；`robot_service.make_http_server` 仍可用）。

在原有接口之上（见 `robot_service` 模块说明）新增（能力盘点 2026-09-29）：

| 方法 | 路径 | 角色 | 说明 |
|---|---|---|---|
| POST | /login `{"user", "password"}` | — | 换会话令牌（启用账号后） |
| POST | /logout | 任意 | 注销当前会话 |
| GET | /me | viewer | 当前用户与角色 |
| GET/POST/DELETE | /users[/<名>] | admin | 用户管理 |
| GET/POST/DELETE | /routines[/<id>] | viewer / operator | 例行任务（"每天 18:00 收拾餐桌"） |
| GET | /notifications?since=<id> | user | 控制台通知 |
| POST | /takeover/start · /takeover/cmd · /takeover/end | operator | 远程接管（遥控底盘 / 手臂） |
| GET | /map/changes | operator | 长期建图：待确认的地图变化 + 预览 |
| POST | /map/changes/apply | operator | 确认并应用地图变化（旧地图保留版本） |
| GET/POST | /ota · /ota/check · /ota/apply · /ota/rollback | admin | 在线升级 |
| GET | /diagnostics | admin | 导出诊断包（zip 路径） |
| GET/POST | /setup | operator | 开箱向导：下一步 / 完成某一步 |

权限：`accounts.required_role(method, path)`；未启用账号时只用共享令牌（等同 admin，旧行为）。
TLS：`make_http_server(..., ssl_context=emb_core.tls.server_context(cert, key))`；
监听非本机地址时必须有令牌或账号，**且**建议 TLS（没有时启动日志告警）。
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from emb_apps.explain import catalog as error_catalog
from emb_core.errors import PlanningError
from emb_core.log import get_logger
from emb_core.types import Pose2D

_log = get_logger(__name__)
_LOCAL = ("127.0.0.1", "localhost", "::1")


def make_http_server(
    service: Any,
    host: str = "127.0.0.1",
    port: int = 8080,
    token: str = "",
    accounts: Any = None,
    ssl_context: Any = None,
) -> ThreadingHTTPServer:
    from emb_apps.accounts import Accounts, AuthError, Forbidden, Session, required_role
    from emb_apps.robot_service import RobotState

    acc: Accounts = accounts if accounts is not None else Accounts(legacy_token=token)
    if accounts is not None and token and not acc.legacy_token:
        acc.legacy_token = token
    if host not in _LOCAL and not (token or acc.enabled):
        raise ValueError("监听非本机地址时必须设置令牌（EMB_ROBOT_TOKEN）或创建账号")
    if host not in _LOCAL and ssl_context is None:
        _log.warning(
            "机器人服务监听非本机地址且未启用 TLS：令牌以明文传输（--tls-cert / --tls-key 启用）"
        )
    stream_stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        server_version = "emb-robot/2"
        session: Session | None = None

        def log_message(self, fmt: str, *args: Any) -> None:
            _log.info(
                "http", extra={"fields": {"client": self.client_address[0], "msg": fmt % args}}
            )

        # ------------------------------------------------------------ 认证 / 权限

        def _bearer(self, allow_query: bool) -> str:
            got = self.headers.get("Authorization", "")
            if got.startswith("Bearer "):
                return got[7:]
            if allow_query:
                return parse_qs(urlparse(self.path).query).get("token", [""])[0]
            return ""

        def _limited(self, method: str, path: str, user: str = "") -> bool:
            """企业待办 E2：限流（急停永不限流）。超限时已回 429，返回 True。"""
            rl = getattr(service, "ratelimiter", None)
            if rl is None:
                return False
            ok, wait = rl.check(method, path, self.client_address[0], user)
            if ok:
                return False
            body = json.dumps({"error": "rate_limited", "retry_after_s": round(wait, 1)}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Retry-After", str(max(1, int(wait + 0.999))))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True

        def _audit(self, method: str, path: str, result: str, **detail: Any) -> None:
            """企业待办 E1：所有写操作与认证失败进审计日志（读操作不记，量太大且不改变状态）。"""
            al = getattr(service, "audit", None)
            if al is None or (method == "GET" and result == "ok"):
                return
            s = self.session
            try:
                al.record(
                    s.user if s else "anonymous",
                    f"{method} {path}",
                    result=result,
                    role=s.role if s else "",
                    ip=self.client_address[0],
                    **detail,
                )
            except OSError:
                _log.warning("审计日志写入失败")

        def _auth(self, method: str, path: str, allow_query: bool = False) -> bool:
            if self._limited(method, path):
                return False
            if not token and not acc.enabled:
                self.session = Session("", "local", "admin", float("inf"))
                return True
            try:
                self.session = acc.authenticate(self._bearer(allow_query))
                acc.require(self.session, required_role(method, path))
                if self._limited(method, path, self.session.user):
                    return False
                return True
            except AuthError as exc:
                self.session = None
                self._audit(method, path, "unauthorized")
                self._send(401, {"error": "unauthorized", "detail": str(exc)})
            except Forbidden as exc:
                self._audit(method, path, "forbidden")
                self._send(403, {"error": "forbidden", "detail": str(exc)})
            return False

        @property
        def user(self) -> str:
            return self.session.user if self.session else ""

        # ------------------------------------------------------------ 输出

        def _lang(self) -> str:
            from emb_apps.i18n import pick_lang

            q = parse_qs(urlparse(self.path).query).get("lang", [""])[0]
            if q in ("zh", "en"):
                return q
            return pick_lang(
                self.headers.get("Accept-Language"), getattr(service, "language", "zh")
            )

        def _send(self, code: int, obj: Any) -> None:
            from emb_apps.i18n import localize_tree

            obj = localize_tree(obj, self._lang())  # 错误码说明按用户语言返回（产品待办 P10）
            body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'self' 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:",
            )
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n > 64 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(n) if n else b"{}"
            d = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(d, Mapping):
                raise ValueError("请求体应为 JSON 对象")
            return dict(d)

        def _need(self, obj: Any, what: str) -> bool:
            if obj is None:
                self._send(404, {"error": "not_enabled", "detail": f"{what}未启用"})
                return False
            return True

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            last_id = self.headers.get("Last-Event-ID", "")
            seq = int(last_id) if last_id.isdigit() else service.last_event_seq
            next_status = 0.0
            try:
                while not stream_stop.is_set():
                    for ev in service.events_since(seq, timeout_s=0.5):
                        seq = ev["seq"]
                        data = json.dumps(ev, ensure_ascii=False, default=str)
                        self.wfile.write(
                            f"id: {seq}\nevent: {ev['kind']}\ndata: {data}\n\n".encode()
                        )
                    now = time.monotonic()
                    if now >= next_status:
                        data = json.dumps(service.status(), ensure_ascii=False, default=str)
                        self.wfile.write(f"event: status\ndata: {data}\n\n".encode())
                        next_status = now + 2.0
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        # ------------------------------------------------------------ GET

        def do_GET(self) -> None:
            u = urlparse(self.path)
            q = parse_qs(u.query)
            path = u.path.rstrip("/") or "/"
            if path in ("/", "/console"):
                from emb_apps.console import console_html

                self._send_html(console_html())
                return
            if path == "/health":
                self._send(200, {"state": service.state.value})
                return
            # 迭代 v46：存活（进程在、HTTP 线程能响应）与就绪（能接任务）分开，供进程管理 / 负载均衡用。
            # 不需要鉴权、不泄露内部细节：只给状态值与是否就绪。
            if path == "/healthz":
                self._send(200, {"alive": True})
                return
            if path == "/readyz":
                ready, why = service.readiness()
                self._send(200 if ready else 503, {"ready": ready, "reason": why})
                return
            if not self._auth("GET", path, allow_query=(path == "/events/stream")):
                return
            if path == "/events/stream":
                self._stream()
            elif path == "/me":
                s = self.session
                self._send(
                    200,
                    {
                        "user": s.user if s else "",
                        "role": s.role if s else "",
                        "accounts_enabled": acc.enabled,
                    },
                )
            elif path == "/map":
                m = service.map_view()
                self._send(200 if m is not None else 404, m or {"error": "no_map"})
            elif path == "/world":
                w = service.world_view()
                self._send(200 if w is not None else 404, w or {"error": "no_world_model"})
            elif path == "/metrics":
                from emb_core.metrics import REGISTRY

                body = REGISTRY.render().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/traces":
                from emb_core.tracing import TRACER

                n = int(q.get("n", ["10"])[0])
                self._send(200, [s.to_dict() for s in TRACER.recent(max(1, min(n, 100)))])
            elif path == "/data/stats":
                g = getattr(service.agent, "generalist", None)
                de = getattr(g, "data_engine", None)
                self._send(
                    200,
                    {"samples": len(de), "buckets": de.stats()[:20]}
                    if de is not None
                    else {"samples": 0, "buckets": [], "note": "数据引擎未启用"},
                )
            elif path == "/errors":
                self._send(200, error_catalog())
            elif path == "/status":
                st = service.status()
                st["takeover"] = (
                    None
                    if service.takeover is None or not service.takeover.active
                    else {"operator": service.takeover.session.operator}
                )
                self._send(200, st)
            elif path == "/skills":
                # 契约 I4 list_skills：技能名 + 一句话说明（不含参数细节）
                self._send(200, {"skills": service.skills()})
            elif path == "/places":
                self._send(
                    200,
                    {
                        k: {"x_m": p.x_m, "y_m": p.y_m, "yaw_rad": p.yaw_rad}
                        for k, p in service.agent.places.items()
                    },
                )
            elif path == "/events":
                n = int(q.get("n", ["50"])[0])
                self._send(200, list(service.events)[-max(1, min(n, 500)) :])
            elif path == "/routines":
                if self._need(service.scheduler, "例行任务"):
                    self._send(
                        200,
                        {
                            "routines": service.scheduler.to_list(),
                            "next": service.scheduler.next_runs(24.0),
                            "quiet_hours": service.scheduler.quiet_hours,
                        },
                    )
            elif path == "/notifications":
                if self._need(service.inbox, "通知"):
                    self._send(200, service.inbox.since(int(q.get("since", ["0"])[0])))
            elif path == "/map/changes":
                if self._need(service.map_updater, "长期建图"):
                    ch = service.map_updater.proposal()
                    self._send(
                        200,
                        {
                            "changes": [c.__dict__ for c in ch][:2000],
                            "count": len(ch),
                            "preview": service.map_updater.preview(ch, 2) if ch else [],
                        },
                    )
            elif path == "/users":
                self._send(
                    200,
                    [
                        {"name": u.name, "role": u.role, "disabled": u.disabled}
                        for u in acc.users.values()
                    ],
                )
            elif path == "/ota":
                if self._need(service.ota, "在线升级"):
                    self._send(200, service.ota.to_dict())
            elif path == "/diagnostics":
                from emb_apps.product import export_diagnostics

                self._send(200, {"path": str(export_diagnostics(service))})
            elif path == "/setup":
                if self._need(service.onboarding, "开箱向导"):
                    self._send(200, service.onboarding.to_dict())
            elif path == "/floors":
                fs = getattr(service, "floors", None)
                if self._need(fs, "多楼层"):
                    self._send(
                        200,
                        {
                            "current": fs.current,
                            "floors": {k: sorted(f.places) for k, f in fs.floors.items()},
                            "waiting": getattr(service, "_floor_wait", None),
                        },
                    )
            elif path == "/admin":
                from emb_apps.console import admin_html

                self._send_html(admin_html())
            else:
                from emb_apps.http_extra import handle_get

                r = handle_get(service, path, q)
                if r is None:
                    self._send(404, {"error": "not_found"})
                else:
                    self._send(*r)

        # ------------------------------------------------------------ POST

        def do_POST(self) -> None:
            path = urlparse(self.path).path.rstrip("/")
            try:
                if path == "/login":
                    if self._limited("POST", path):
                        return
                    body = self._body()
                    user = str(body.get("user", ""))
                    try:
                        s = acc.login(user, str(body.get("password", "")))
                    except AuthError as exc:
                        self.session = None
                        self._audit("POST", path, "login_failed", user=user)
                        self._send(401, {"error": "unauthorized", "detail": str(exc)})
                        return
                    self.session = s
                    self._audit("POST", path, "login_ok")
                    self._send(
                        200,
                        {
                            "token": s.token,
                            "user": s.user,
                            "role": s.role,
                            "expires_s": s.expires_s,
                        },
                    )
                    return
                if path == "/logout":
                    acc.logout(self._bearer(False))
                    self._send(200, {"ok": True})
                    return
                if not self._auth("POST", path):
                    return
                body = self._body()
                self._audit("POST", path, "attempt", keys=sorted(body)[:10])
                self._post(path, body)
            except PlanningError as exc:
                # HybridPlanner 的 PlanDeclined 带 kind（stop / refuse_unsafe / clarify / unsupported）和追问选项
                extra = exc.to_dict() if callable(getattr(exc, "to_dict", None)) else {}
                self._send(400, {"error": "planning_failed", "detail": str(exc), **extra})
            except PermissionError as exc:
                self._send(409, {"error": "conflict", "detail": str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                self._send(400, {"error": "bad_request", "detail": str(exc)})

        def _busy(self) -> bool:
            """接管期间拒绝下任务（避免与遥控抢手臂）。"""
            if service.takeover is not None and service.takeover.active:
                self._send(409, {"error": "takeover_active", "detail": "正在远程接管"})
                return True
            if service.state is RobotState.FAULT:
                self._send(409, {"error": "fault", "reason": service.fault_reason})
                return True
            return False

        def _post(self, path: str, body: dict[str, Any]) -> None:
            if path == "/tasks/plan":
                # 契约 I4 run_task(dry_run)：只规划、不入队，给主人确认用；听不懂 → 400 planning_failed
                if self._busy():
                    return
                self._send(200, service.plan_preview(str(body.get("instruction", ""))))
            elif path == "/tasks":
                if self._busy():
                    return
                t = service.submit(str(body.get("instruction", "")), owner=self.user)
                self._send(201, t.to_dict())
            elif path == "/answer":
                t = service.answer(str(body.get("value", "")))
                self._send(201, t.to_dict())
            elif path.startswith("/tasks/") and path.endswith("/retry"):
                if self._busy():
                    return
                try:
                    t = service.retry(path.split("/")[2])
                except KeyError:
                    self._send(404, {"error": "not_found"})
                    return
                self._send(201, t.to_dict())
            elif path == "/pause":
                service.pause()
                self._send(200, {"ok": True})
            elif path == "/resume":
                service.resume()
                self._send(200, {"ok": True})
            elif path == "/estop":
                service.trigger_estop(str(body.get("reason", "operator_estop")))
                self._send(200, {"ok": True, "state": service.state.value})
            elif path == "/reset":
                user = self.session.user if self.session else ""
                try:
                    ok = service.reset(
                        user=user, note=str(body.get("note", ""))
                    )  # 迭代 v50：复位留痕
                except ValueError as exc:
                    self._send(400, {"error": str(exc)})
                    return
                self._send(
                    200 if ok else 409,
                    {"ok": ok, "state": service.state.value, "fault": service.fault_reason},
                )
            elif path == "/relocalize":
                p = Pose2D(float(body["x_m"]), float(body["y_m"]), float(body.get("yaw_rad", 0.0)))
                ok = service.relocalize(p)
                self._send(200 if ok else 409, {"ok": ok})
            elif path == "/users":
                u = acc.add_user(
                    str(body["name"]),
                    str(body["password"]),
                    str(body.get("role", "user")),
                    by=self.user,
                )
                self._send(201, {"name": u.name, "role": u.role})
            elif path == "/routines":
                if self._need(service.scheduler, "例行任务"):
                    service.submit_check(str(body.get("instruction", "")))
                    r = service.scheduler.add({**body, "owner": self.user})
                    self._send(201, r.__dict__ | {"days": list(r.days)})
            elif path.startswith("/routines/") and path.endswith(("/enable", "/disable")):
                if self._need(service.scheduler, "例行任务"):
                    r = service.scheduler.set_enabled(path.split("/")[2], path.endswith("/enable"))
                    self._send(200, r.__dict__ | {"days": list(r.days)})
            elif path == "/takeover/start":
                if self._need(service.takeover, "远程接管"):
                    if service.state is RobotState.FAULT:
                        self._send(409, {"error": "fault", "detail": "先复位再接管"})
                        return
                    tok = service.takeover.start(self.user)
                    self._send(
                        200, {"takeover_token": tok, "ttl_s": service.takeover.session.ttl_s}
                    )
            elif path == "/takeover/cmd":
                if self._need(service.takeover, "远程接管"):
                    self._send(
                        200,
                        service.takeover.command(
                            str(body.get("takeover_token", "")), dict(body.get("cmd") or {})
                        ),
                    )
            elif path == "/takeover/end":
                if self._need(service.takeover, "远程接管"):
                    ok = service.takeover.end(str(body.get("takeover_token", "")))
                    self._send(200 if ok else 409, {"ok": ok})
            elif path == "/floor/arrived":
                g = getattr(service.agent, "generalist", None)
                fn = getattr(g, "floor_nav", None)
                if self._need(fn, "多楼层"):
                    fn.confirm()
                    self._send(200, {"ok": True})
            elif path == "/floor/arrived":
                self._send(200, {"ok": service.floor_arrived()})
            elif path.startswith("/users/") and path.endswith("/role"):
                acc.set_role(path.split("/")[2], str(body["role"]), by=self.user)
                self._send(200, {"ok": True})
            elif path == "/map/changes/apply":
                if self._need(service.map_updater, "长期建图"):
                    self._send(200, service.apply_map_changes(user=self.user))
            elif path == "/ota/check":
                if self._need(service.ota, "在线升级"):
                    ok, why = service.ota.check()
                    self._send(200, {"available": ok, "detail": why, **service.ota.to_dict()})
            elif path == "/ota/apply":
                if self._need(service.ota, "在线升级"):
                    ok, why = (
                        service.ota.download()
                        if service.ota.state.stage == "available"
                        else (True, "")
                    )
                    if ok:
                        ok, why = service.ota.apply(
                            service.status(),
                            service.takeover is not None and service.takeover.active,
                        )
                    self._send(
                        200 if ok else 409, {"ok": ok, "detail": why, **service.ota.to_dict()}
                    )
            elif path == "/ota/rollback":
                if self._need(service.ota, "在线升级"):
                    ok, why = service.ota.rollback("operator")
                    self._send(200 if ok else 409, {"ok": ok, "detail": why})
            elif path == "/setup":
                if self._need(service.onboarding, "开箱向导"):
                    step = str(body.get("step", ""))
                    if body.get("skip"):
                        ok, why = service.onboarding.skip(step)
                    else:
                        ok, why = service.onboarding.complete(step, dict(body.get("data") or {}))
                    self._send(
                        200 if ok else 409,
                        {"ok": ok, "detail": why, **service.onboarding.to_dict()},
                    )
            else:
                from emb_apps.http_extra import handle_post

                r = handle_post(service, path, body, self.user)
                if r is None:
                    self._send(404, {"error": "not_found"})
                else:
                    self._send(*r)

        # ------------------------------------------------------------ DELETE

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path.rstrip("/")
            if not self._auth("DELETE", path):
                return
            self._audit("DELETE", path, "attempt")
            try:
                if path.startswith("/tasks/"):
                    tid = path.rsplit("/", 1)[-1]
                    owner = service.task_owner.get(tid, "")
                    s = self.session
                    # 普通用户只能取消自己的任务；operator 以上可以取消任何任务
                    if s is not None and s.role == "user" and owner and owner != s.user:
                        self._send(403, {"error": "forbidden", "detail": "只能取消自己下达的任务"})
                        return
                    ok = service.cancel(tid)
                    self._send(200 if ok else 404, {"ok": ok})
                elif path.startswith("/routines/"):
                    ok = service.scheduler is not None and service.scheduler.remove(
                        path.rsplit("/", 1)[-1]
                    )
                    self._send(200 if ok else 404, {"ok": ok})
                elif path.startswith("/users/"):
                    acc.remove_user(path.rsplit("/", 1)[-1], by=self.user)
                    self._send(200, {"ok": True})
                elif path.startswith("/zones/") and service.zones is not None:
                    ok = service.zones.remove(path.rsplit("/", 1)[-1])
                    if ok:
                        from emb_apps.nav_awareness import attach_zones

                        attach_zones(service.agent, service.zones)
                    self._send(200 if ok else 404, {"ok": ok})
                else:
                    self._send(404, {"error": "not_found"})
            except (ValueError, KeyError) as exc:
                self._send(400, {"error": "bad_request", "detail": str(exc)})

    class _Server(ThreadingHTTPServer):
        daemon_threads = True

        def shutdown(self) -> None:
            stream_stop.set()
            super().shutdown()

    srv = _Server((host, int(port)), Handler)
    if ssl_context is not None:
        from emb_core.tls import wrap_server

        wrap_server(srv, ssl_context)
    return srv
