"""机器人常驻服务（ADR-0022）：产品形态的运行时——状态机 + 任务队列 + 操作员 API + 健康监控 + 自动回充。

    emb serve-robot --experiment humanoid_real --host 0.0.0.0 --port 8080    # 令牌从 EMB_ROBOT_TOKEN 读取

## 状态机

    BOOTING ──自检通过、重定位成功──▶ IDLE ◀──────────────┐
       │                              │ 收到任务            │ 完成 / 失败（记录原因）
       │失败                          ▼                     │
       ▼                           WORKING ─────────────────┘
    FAULT ◀── 健康检查失败 / 设备异常 / 安全急停 ──  任意状态
       │ 操作员 reset（设备恢复后）                   IDLE 且电量低 → CHARGING → IDLE
       ▼
    BOOTING                        PAUSED（操作员暂停；当前技能结束后停下，resume 继续队列）

- 同一时刻只执行一个任务；任务在工作线程中执行，API 线程只改队列和标志；
- **急停**：API `/estop` 或键盘急停 → `SoftwareEStop.trigger()`（所有安全链锁存、底盘零速），状态 → FAULT；
  解除需要操作员 `/reset`，并且重新自检通过；
- **健康监控**（`HealthMonitor`，1 Hz）：各设备数据新鲜度、舵机温度 / 电压、底盘状态、定位得分、电量；
  严重问题 → FAULT，警告 → 记录并在 `/status` 中显示；
- **空闲回充**：IDLE 时电量低于 `idle_recharge_soc` 自动去充电桩；
- 所有状态变化、任务结果写遥测（`emb_data.telemetry`），`/status` 与 `/events` 可查询。

## API（JSON over HTTP，默认只监听 127.0.0.1；监听其他地址必须设置令牌）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | /status | 状态、当前任务、队列、位姿、电量、健康问题 |
| GET | /places | 可去的地点 |
| GET | /events?n=50 | 最近事件 |
| POST | /tasks `{"instruction": "..."}` | 加入任务队列，返回任务 id（先做规划校验，不合法直接 400） |
| DELETE | /tasks/<id> | 取消排队中的任务 |
| POST | /pause · /resume | 暂停 / 继续队列 |
| POST | /estop | 软件急停 |
| POST | /reset | 故障复位（重新自检 + 重定位） |
| POST | /relocalize `{"x_m", "y_m", "yaw_rad"}` | 操作员给定位姿并重定位 |
| POST | /tasks/<id>/retry | 重新执行一条已结束的任务（控制台"重试"按钮） |
| GET | /events/stream | 事件推送（SSE）：`state` / `task_*` / `relocalize` 等，每 2 s 附带 `status` |
| GET | /map | 静态占据栅格（`rows` 为行字符串，`#` 占据、`.` 空闲；北在上）+ 命名地点 |
| GET | /errors | 错误码表（码、人话、建议动作） |
| GET | / | 操作员网页控制台（静态页面；令牌在页面里输入，只保存在浏览器会话中） |

认证：请求头 `Authorization: Bearer <token>`；GET /status 也需要令牌（位姿属于隐私信息）。
浏览器 `EventSource` 不能加请求头，`/events/stream` 额外接受 `?token=`（只在该路径上接受；
仍建议只在本机或内网 + HTTPS 反向代理下使用）。`/` 与 `/health` 不需要令牌（不含隐私数据）。

面向用户的字段：失败任务的 `explanation`、`/status` 的 `fault_explanation` 与每个健康问题的 `explanation`
（`emb_apps.explain`：错误码 + 一句话 + 建议动作 + 控制台按钮）。
"""

from __future__ import annotations

import enum
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from typing import Any

from emb_apps.explain import explain
from emb_apps.health import HealthIssue, HealthMonitor

# HealthIssue / HealthMonitor / stop_category / make_stop_manager 已拆到 health.py、stop_policy.py；这里继续导出，旧的导入路径不变
from emb_apps.stop_policy import make_stop_manager, stop_category
from emb_core.errors import PlanningError
from emb_core.log import get_logger
from emb_core.types import Pose2D

_log = get_logger(__name__)

__all__ = [
    "HealthIssue",
    "HealthMonitor",
    "RobotService",
    "RobotState",
    "Task",
    "make_http_server",
    "make_stop_manager",
    "stop_category",
]


class RobotState(enum.Enum):
    BOOTING = "booting"
    IDLE = "idle"
    WORKING = "working"
    PAUSED = "paused"
    CHARGING = "charging"
    FAULT = "fault"


@dataclass
class Task:
    id: str
    instruction: str
    created_s: float
    status: str = "queued"  # queued / running / succeeded / failed / cancelled
    reason: str = ""
    started_s: float | None = None
    finished_s: float | None = None
    recoveries: dict[str, int] = field(default_factory=dict)
    result: dict[str, Any] | None = None  # 通用能力层的详细结果（意图、计划、追问、说明）

    def to_dict(self) -> dict[str, Any]:
        d = {
            k: getattr(self, k)
            for k in (
                "id",
                "instruction",
                "status",
                "reason",
                "created_s",
                "started_s",
                "finished_s",
                "recoveries",
                "result",
            )
        }
        # 失败的任务附带人话解释与建议动作（产品升级方案 v4 §4.3）
        d["explanation"] = explain(self.reason).to_dict() if self.status == "failed" else None
        if self.instruction.startswith("@answer:"):
            d["instruction"] = "回答：" + self.instruction.split(":", 1)[1]
        return d


# ---------------------------------------------------------------- 健康监控


# ---------------------------------------------------------------- 服务


class RobotService:
    """常驻服务。`agent` 是 `HumanoidAgent`，`mission` 是 `MissionAgent`，`estop` 是 `SoftwareEStop`。"""

    def __init__(
        self,
        agent: Any,
        mission: Any,
        estop: Any,
        self_check: Callable[[], tuple[bool, str]] | None = None,
        idle_recharge_soc: float = 0.3,
        health_period_s: float = 1.0,
        initial_pose: Pose2D | None = None,
        max_history: int = 200,
    ) -> None:
        self.agent = agent
        self.mission = mission
        self.estop = estop
        self._self_check = self_check
        self.idle_recharge_soc = float(idle_recharge_soc)
        self.health = HealthMonitor(agent)
        self._health_period = float(health_period_s)
        self._initial_pose = initial_pose
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.state = RobotState.BOOTING
        self.fault_reason = ""
        self.queue: deque[Task] = deque()
        self.history: deque[Task] = deque(maxlen=max_history)
        self.current: Task | None = None
        self.issues: list[HealthIssue] = []
        self.events: deque[dict[str, Any]] = deque(maxlen=500)
        self._event_seq = 0
        self._event_cond = threading.Condition()
        self._paused = False
        self._threads: list[threading.Thread] = []
        # v7：SLO（G10）、取消令牌（G11）、指标（G7）
        from emb_apps.slo import SloTracker
        from emb_core.cancel import CancelToken
        from emb_core.metrics import REGISTRY

        self.slo = SloTracker()
        self._cancel = CancelToken()
        self._m_tasks = REGISTRY.counter("tasks_total", "任务数", ["status"])
        self._m_task_s = REGISTRY.histogram("task_duration_seconds", "任务墙钟耗时", ["status"])
        self._m_state = REGISTRY.gauge("robot_state", "当前状态（1 = 处于该状态）", ["state"])
        self._m_faults = REGISTRY.counter("faults_total", "进入故障次数")
        self._m_interventions = REGISTRY.counter(
            "interventions_total", "人工干预（复位 / 急停 / 取消运行中任务）", ["kind"]
        )
        # 能力盘点 2026-09-29：产品层（均为可选，由 `attach_product` 设置；None = 未启用）
        self.scheduler: Any = None  # emb_apps.scheduler.Scheduler：例行任务
        self.takeover: Any = None  # emb_apps.takeover.TakeoverController：远程接管
        self.notifier: Any = None  # emb_apps.notify.Notifier：消息推送
        self.inbox: Any = None  # emb_apps.notify.InboxChannel：控制台通知
        self.ota: Any = None  # emb_apps.ota.OtaManager：在线升级
        self.onboarding: Any = None  # emb_apps.onboarding.Onboarding：开箱向导
        self.map_updater: Any = None  # emb_mapping.map_update.MapUpdater：长期建图
        self.uploader: Any = None  # emb_apps.diagnostics.AutoUploader：故障诊断包
        # 产品待办 2026-09-29（docs/history/product-gap-todo.md）
        self.checkpoint: Any = None  # emb_apps.checkpoint.Checkpoint：断电恢复
        self.interrupted: Any = None  # checkpoint.Recovery：上次中断的任务（待操作员处理）
        self.resources: Any = None  # emb_apps.resources.ResourceMonitor：主机资源
        self.zones: Any = None  # emb_mapping.zones.ZoneSet：禁行 / 慢行 / 隐私区
        self.privacy: Any = None  # emb_apps.privacy.PrivacyGuard
        self.energy: Any = None  # emb_apps.energy.EnergyModel：任务耗电估计
        self.config_store: Any = None  # emb_core.config_store.ConfigStore：配置快照
        self.teach: Any = None  # emb_apps.teach.TeachSession：教新物体
        self.arm_guard: Any = None  # emb_apps.arm_guard.ArmGuard：手臂工作区有人 → 降速 / 停
        # 企业待办（docs/history/enterprise-todo.md）
        self.audit: Any = None  # emb_apps.audit.AuditLog：哈希链审计日志
        self.ratelimiter: Any = None  # emb_apps.ratelimit.RateLimiter：接口限流
        self.integrations: Any = None  # emb_apps.integrations.Integrations：出站事件订阅
        self.maintenance: Any = None  # emb_apps.predictive.FleetHealthMonitor：预测性维护
        self.stops: Any = None  # emb_safety.stop_categories.StopManager：IEC 60204-1 停止类别
        # 集成待办 P0-3 / P1-4（emb_apps.assembly 设置）
        self.assembly_manifest: list[dict[str, Any]] | None = None  # /status.assembly
        self.effective_config: dict[str, Any] | None = None  # 诊断包 config.json
        self.assembly_drift_fn: Callable[[], dict[str, Any]] | None = (
            None  # 迭代 v17：Assembly.drift
        )
        self.assembly_fingerprint = ""  # 迭代 v22：装配指纹（清单哈希）
        self.capability_catalog: list[dict[str, Any]] | None = (
            None  # 迭代 v67：configs/product/capabilities.yaml
        )
        self.require_reset_note = False  # 迭代 v50：product.require_reset_note
        self.supervisor_status_fn: Callable[[], dict[str, Any]] | None = None  # 迭代 v24
        # 阶段 A′：操作员 /reset 时一并解除安全监督锁存（监督方要求心跳已恢复，否则返回 False）
        self.supervisor_reset_fn: Callable[[], bool] | None = None
        self.boot_heartbeat_max_s = 120.0  # 开机期间代发心跳的上限（见 boot()）
        self.map_yaml: Any = None  # 静态地图（导航配置 map.pgm）
        self.arm_guard_hz = 8.0
        self.event_listeners: list[Callable[[dict[str, Any]], None]] = []
        self._last_routine_check = 0.0
        self.task_owner: dict[str, str] = {}  # 任务 id → 提交者（多用户：只能取消自己的任务）
        estop.on_trigger(lambda why: self._fault(f"estop: {why}"))

    # ---------------------------------------------------------------- 状态

    def _event(self, kind: str, **fields: Any) -> None:
        with self._event_cond:
            self._event_seq += 1
            ev = {"seq": self._event_seq, "t": round(time.time(), 3), "kind": kind, **fields}
            self.events.append(ev)
            self._event_cond.notify_all()
        self.agent.emit("service", event=kind, **fields)
        _log.info("服务事件", extra={"fields": ev})
        for fn in list(self.event_listeners):  # 通知、诊断包自动生成等（不能影响主流程）
            try:
                fn(ev)
            except Exception as exc:
                _log.warning("事件监听失败", extra={"fields": {"error": str(exc)}})

    def events_since(self, seq: int, timeout_s: float = 0.0) -> list[dict[str, Any]]:
        """返回序号大于 `seq` 的事件；没有新事件时最多等待 `timeout_s`（事件推送用）。"""
        with self._event_cond:
            if self._event_seq <= seq and timeout_s > 0:
                self._event_cond.wait(timeout_s)
            return [e for e in self.events if e["seq"] > seq]

    @property
    def last_event_seq(self) -> int:
        return self._event_seq

    def _set_state(self, st: RobotState, why: str = "") -> None:
        with self._lock:
            if self.state is st:
                return
            old, self.state = self.state, st
        for s in RobotState:
            self._m_state.set(1.0 if s is st else 0.0, state=s.value)
        self._event("state", old=old.value, new=st.value, reason=why)

    def _fault(self, reason: str) -> None:
        with self._lock:
            self.fault_reason = reason
            first = self.state is not RobotState.FAULT
        if first:
            self.slo.fault()
            self._m_faults.inc()
            if reason.startswith("estop"):
                self.slo.intervention()
                self._m_interventions.inc(kind="estop")
        self._cancel.cancel(f"fault: {reason}")  # 运行中的任务在下一个技能边界停下
        self._set_state(RobotState.FAULT, reason)
        base = self.agent.session.robot.base
        try:
            if base is not None:
                base.stop()
        except Exception:
            pass
        if self.stops is not None:
            try:
                self.stops.request(stop_category(reason, self.agent), reason)
            except Exception as exc:
                _log.error("停止类别执行失败", extra={"fields": {"error": str(exc)}})

    def _repower(self) -> None:
        """类别 0 / 1 断电后的复位：重新使能执行器（真机：设备 connect 重新上扭矩；仿真：无操作）。"""
        try:
            self.agent.session.robot.connect()
        except Exception as exc:
            _log.warning("重新上电失败", extra={"fields": {"error": str(exc)}})
        if self.stops is not None:
            self.stops.powered = True

    def boot(self) -> bool:
        """自检 → 重定位 → IDLE；任一失败 → FAULT。

        首次开机时健康线程还没启动（`start()` 在 `boot()` 之后），没人驱动业务心跳，
        自检 + 重定位耗时超过监督超时就会锁存（阶段 A′ 冒烟实测）。因此开机期间由 `_boot_heartbeat`
        代为心跳，最长 `boot_heartbeat_max_s`：开机卡住超过上限 → 心跳停 → 监督仍会锁存。
        """
        stop_hb = self._boot_heartbeat()
        try:
            return self._boot()
        finally:
            stop_hb()

    def _boot_heartbeat(self) -> Callable[[], None]:
        hb = getattr(self.agent, "heartbeat", None)
        if hb is None or any(t.name == "robot-health" and t.is_alive() for t in self._threads):
            return lambda: None  # 没有监督心跳，或健康线程已在驱动心跳（/reset 时）
        done = threading.Event()
        deadline = time.monotonic() + self.boot_heartbeat_max_s

        def _run() -> None:
            hb.beat()
            while not done.wait(0.1) and time.monotonic() < deadline:
                hb.beat()

        th = threading.Thread(target=_run, name="robot-boot-heartbeat", daemon=True)
        th.start()

        def stop() -> None:
            done.set()
            th.join(timeout=1.0)

        return stop

    def _boot(self) -> bool:
        from emb_apps.humanoid import start_on_robot

        self._set_state(RobotState.BOOTING)
        if self._self_check is not None:
            ok, detail = self._self_check()
            if not ok:
                self._fault(f"self_check_failed: {detail}")
                return False
        try:
            if not start_on_robot(self.agent, self._initial_pose):
                self._fault(
                    "relocalize_failed：请把机器人推到已知地点（如充电桩）后 /relocalize 或 /reset"
                )
                return False
        except Exception as exc:
            self._fault(f"boot_error: {type(exc).__name__}: {exc}")
            return False
        # 阶段 A′：开机过程中急停 / 安全监督已锁存（例如开机期间心跳超时）→ 不能报 IDLE，保持 FAULT 等操作员 /reset
        if getattr(self.estop, "triggered", False):
            self._fault(f"estop: {getattr(self.estop, 'reason', '') or 'triggered_during_boot'}")
            return False
        sup = self._supervisor_status()
        if sup is not None and sup.get("latched"):
            self._fault("safety_supervisor: " + "、".join(str(r) for r in sup.get("reasons") or ()))
            return False
        with self._lock:
            self.fault_reason = ""
        # 产品待办 P6：上次异常中断（断电 / 崩溃）→ 提示操作员，不自动续做；手里可能有东西时暂停队列
        if self.checkpoint is not None and self.interrupted is None:
            rec = self.checkpoint.recover()
            if rec is not None:
                self.interrupted = rec
                self._event("task_interrupted", **rec.to_dict())
                if rec.holding:
                    with self._lock:
                        self._paused = True
        self._set_state(RobotState.PAUSED if self._paused else RobotState.IDLE, "booted")
        return True

    def resolve_interrupted(self, action: str) -> dict[str, Any]:
        """操作员处理上次中断：`dismiss`（已手动处理）/ `redo`（重做那条任务）/ `put_down`（放到最近台面）。"""
        rec = self.interrupted
        if rec is None:
            return {"ok": True, "note": "没有中断的任务"}
        out: dict[str, Any] = {"ok": True}
        if action == "redo":
            out["task"] = self.submit(rec.instruction).to_dict()
        elif action == "put_down":
            g = getattr(self.agent, "generalist", None)
            if g is None or not rec.holding:
                raise ValueError("没有可放下的东西")
            out["task"] = self.submit(
                "把手里的东西放回去" if g.origin else "把它放到最近的台面上"
            ).to_dict()
        elif action != "dismiss":
            raise ValueError("action 应为 dismiss / redo / put_down")
        self.interrupted = None
        if self.checkpoint is not None:
            self.checkpoint.clear()
        self._event("task_interrupted_resolved", action=action, id=rec.task_id)
        return out

    # ---------------------------------------------------------------- 队列

    def submit_check(self, instruction: str) -> str:
        """只校验"听得懂"（不入队）：例行任务登记时用。返回规范化后的指令。"""
        from emb_task.catalog import validate_plan

        text = str(instruction).strip()
        if not text:
            raise PlanningError("指令为空")
        g = getattr(self.agent, "generalist", None)
        if g is not None:
            # 通用能力层：入队前只检查"听得懂"（多子句逐句检查）；落地在执行时基于最新世界模型
            clauses = g.split_clauses(text) if hasattr(g, "split_clauses") else [text]
            try:
                for c in clauses:
                    g.parse(c)
            except PlanningError:
                if len(clauses) == 1:
                    raise
                g.parse(text)
        else:
            ex = self.agent.executor
            try:
                plan = ex._planner.plan(text, {"state": {}})
            except PlanningError as exc:
                if getattr(exc, "kind", "") == "stop":
                    # 说的是"停下"：不排任务，直接停（停下永远安全，预演也照做）；快速停止仍走 /estop 和 MCP stop
                    n = self._stop_all()
                    raise type(exc)(
                        "stop", "好的，已经停下。" if n else "好的，现在没有在做的事。"
                    ) from exc
                raise
            validate_plan(plan, ex._catalog, {})
        return text

    def _stop_all(self) -> int:
        """取消排队中的和正在做的任务，返回取消了几件。"""
        with self._lock:
            ids = ([self.current.id] if self.current is not None else []) + [
                t.id for t in self.queue
            ]
        return sum(1 for i in ids if self.cancel(i))

    # ---------------------------------------------------------- 预演（契约 I4 run_task dry_run）
    _SAY = {
        "navigate_to": "去{target}",
        "pick": "拿起{object}",
        "place": "放到{location}",
        "go_home": "回待命点",
        "open": "打开{object}",
        "close": "关上{object}",
        "press": "按{object}",
        "find": "找{object}",
    }
    _PLACE_ZH = {
        "home": "待命点",
        "table": "餐桌",
        "counter": "台面",
        "desk": "书桌",
        "sofa": "沙发",
        "charger": "充电桩",
        "tv": "电视柜",
        "desk_work": "工作台",
        "bowl": "碗里",
        "cube": "方块",
        "cup": "杯子",
        "corridor": "走廊",
        "study": "书房",
        "master_door": "主卧门口",
        "balcony": "阳台",
        "kids_door": "儿童房门口",
        "storage_door": "储物间门口",
    }

    def skills(self) -> list[dict[str, str]]:
        ex = getattr(self.agent, "executor", None)
        cat = getattr(ex, "_catalog", None)
        if cat is None:
            return []
        return [
            {"name": n, "description": (cat.get(n).description or n)[:200]} for n in cat.names()
        ]

    def _say(self, skill: str, args: dict[str, Any]) -> str:
        zh = {k: self._PLACE_ZH.get(str(v), str(v)) for k, v in args.items()}
        try:
            return self._SAY[skill].format(**zh)
        except (KeyError, IndexError):
            return skill + (" " + " ".join(f"{v}" for v in zh.values()) if zh else "")

    def plan_preview(self, instruction: str) -> dict[str, Any]:
        """只规划、不入队：返回给主人确认的步骤（技能 + 一句人话）。听不懂抛 PlanningError（HTTP 400）。"""
        text = self.submit_check(instruction)
        steps: list[dict[str, str]] = []
        g = getattr(self.agent, "generalist", None)
        try:
            if g is not None:
                clauses = g.split_clauses(text) if hasattr(g, "split_clauses") else [text]
                for c in clauses:
                    it = g.parse(c)
                    comp = g.compile(it) if hasattr(g, "compile") else None
                    plan = getattr(comp, "plan", None)
                    if plan is not None:
                        steps += [
                            {"skill": st.skill, "say": self._say(st.skill, dict(st.args))}
                            for st in plan.steps
                        ]
                    elif getattr(comp, "clarification", None) is not None:
                        steps.append(
                            {
                                "skill": "ask",
                                "say": str(
                                    getattr(comp.clarification, "question", "需要先问清楚一件事")
                                ),
                            }
                        )
                    else:
                        steps.append({"skill": it.verb, "say": c})
            else:
                plan = self.agent.executor._planner.plan(text, {"state": {}})
                steps = [
                    {"skill": st.skill, "say": self._say(st.skill, dict(st.args))}
                    for st in plan.steps
                ]
        except PlanningError:
            raise
        except Exception as exc:  # 预演只是给人看的：世界模型暂时取不到就退回到整句
            _log.warning("plan_preview 细化失败，退回整句：%s", exc)
            steps = [{"skill": "task", "say": text}]
        steps = steps[:20] or [{"skill": "task", "say": text}]
        return {
            "instruction": text,
            "steps": steps,
            "summary": "，".join(s["say"] for s in steps)[:80],
        }

    def apply_map_changes(self, user: str = "") -> dict[str, Any]:
        """操作员确认长期建图的变化：生成新地图 → 替换规划器与定位器的静态地图 → 保存新版本（旧版保留）。"""
        mu = self.map_updater
        if mu is None:
            raise ValueError("长期建图未启用")
        if self.state is RobotState.WORKING:
            raise PermissionError("任务执行中不能更换地图，空闲时再确认")
        ch = mu.proposal()
        if not ch:
            return {"ok": True, "applied": 0}
        protect = [(p.x_m, p.y_m) for p in self.agent.places.values()]
        new = mu.apply(ch, protect)
        from emb_apps.product import swap_static_map

        saved = swap_static_map(self, new)
        mu.grid = new
        self._event("map_updated", cells=len(ch), by=user, saved=str(saved or ""))
        return {"ok": True, "applied": len(ch), "saved": str(saved or "")}

    def floor_arrived(self) -> bool:
        """换层时人帮完忙（电梯到了 / 搬到了）：通知多楼层执行器继续。"""
        fx = getattr(self, "floor_exec", None)
        ok = bool(fx is not None and fx.arrived())
        if ok:
            self._event("floor_arrived")
        return ok

    def submit(self, instruction: str, owner: str = "") -> Task:
        """规划校验通过才入队（不合法指令直接拒绝，避免机器人开始执行后才发现做不了）。"""
        text = self.submit_check(instruction)
        t = Task(uuid.uuid4().hex[:8], text, time.time())
        with self._lock:
            self.queue.append(t)
            if owner:
                self.task_owner[t.id] = owner
                if len(self.task_owner) > 1000:
                    self.task_owner.pop(next(iter(self.task_owner)))
        self._event("task_queued", id=t.id, instruction=text, owner=owner)
        self._wake.set()
        return t

    def answer(self, value: str) -> Task:
        """回答追问（通用能力层）：作为一条特殊任务入队，由工作线程调用 `generalist.answer`。"""
        g = getattr(self.agent, "generalist", None)
        if g is None or g.pending is None:
            raise PlanningError("没有待回答的问题")
        v = str(value).strip()
        if not v:
            raise PlanningError("回答为空")
        t = Task(uuid.uuid4().hex[:8], f"@answer:{v}", time.time())
        with self._lock:
            self.queue.append(t)
        self._event("task_queued", id=t.id, instruction=t.instruction)
        self._wake.set()
        return t

    def world_view(self) -> dict[str, Any] | None:
        g = getattr(self.agent, "generalist", None)
        if g is None:
            return None
        return {
            "surfaces": {
                k: {"names": list(s.names), "place": s.place} for k, s in g.world.surfaces.items()
            },
            "objects": g.snapshot(),
            "pending_question": None if g.pending is None else g.pending[1],
        }

    def retry(self, task_id: str) -> Task:
        """把一条已结束的任务按原指令重新入队（控制台"重试"）。找不到时抛 KeyError。"""
        with self._lock:
            old = next((t for t in reversed(self.history) if t.id == task_id), None)
        if old is None:
            raise KeyError(f"没有已结束的任务 {task_id}")
        return self.submit(old.instruction)

    def map_view(self, step: int = 2) -> dict[str, Any] | None:
        """静态地图的紧凑表示（控制台画地图用）：每 `step` 个栅格取一个，行字符串北在上。"""
        planner = getattr(getattr(self.agent, "navigator", None), "planner", None)
        grid = getattr(planner, "_static", None) or getattr(planner, "grid", None)
        if grid is None or not hasattr(grid, "grid"):
            return None
        g = grid.grid[::step, ::step]
        rows = ["".join("#" if v else "." for v in row) for row in g[::-1]]
        return {
            "resolution_m": float(grid.resolution_m) * step,
            "origin_xy_m": list(grid.origin_xy_m),
            "width": int(g.shape[1]),
            "height": int(g.shape[0]),
            "rows": rows,
            "places": {
                k: {"x_m": p.x_m, "y_m": p.y_m, "yaw_rad": p.yaw_rad}
                for k, p in self.agent.places.items()
            },
        }

    def cancel(self, task_id: str) -> bool:
        """取消排队中的任务；取消**运行中**的任务（G11）：协作式，在下一个技能边界停下并把手里的东西放回原处。"""
        with self._lock:
            if self.current is not None and self.current.id == task_id:
                self._cancel.cancel("operator_cancel")
                self.slo.intervention()
                self._m_interventions.inc(kind="cancel_running")
                self._event("task_cancelling", id=task_id)
                return True
            for t in list(self.queue):
                if t.id == task_id:
                    self.queue.remove(t)
                    t.status = "cancelled"
                    self.history.append(t)
                    self._event("task_cancelled", id=t.id)
                    return True
        return False

    def pause(self) -> None:
        with self._lock:
            self._paused = True
        if self.state is RobotState.IDLE:
            self._set_state(RobotState.PAUSED, "operator")

    def resume(self) -> None:
        with self._lock:
            self._paused = False
        if self.state is RobotState.PAUSED:
            self._set_state(RobotState.IDLE, "operator")
        self._wake.set()

    def trigger_estop(self, reason: str = "operator_estop") -> None:
        self.estop.trigger(reason)

    def reset(self, user: str = "", note: str = "") -> bool:
        """故障复位：解除安全锁存（设备侧急停必须已恢复）→ 重新 boot。

        迭代 v50：复位留痕——谁（`user`）、为什么（`note`）、复位前的故障原因，写事件与审计日志；
        `require_reset_note = True` 时没有说明的复位被拒绝（抛 `ValueError("reset_note_required")`）。
        """
        if self.require_reset_note and not note.strip():
            raise ValueError("reset_note_required")
        prev = self.fault_reason
        self._event("reset", user=user, note=note[:200], previous_fault=prev)
        if self.audit is not None:
            try:
                self.audit.record(
                    user or "unknown", "reset", target="robot", note=note[:200], previous_fault=prev
                )
            except Exception:  # 审计写失败不阻止复位（审计模块自己会告警）
                _log.warning("复位审计记录失败")
        if self.stops is not None:
            self.stops.release(manual_reset=True)
            if not self.stops.powered:
                self._repower()
        self.slo.intervention()
        self._m_interventions.inc(kind="reset")
        s = self.agent.session
        for chain in s.safety.values():
            chain.reset()
        if s.base_safety is not None:
            s.base_safety.reset()
        if self.supervisor_reset_fn is not None:
            try:
                ok_sup = bool(self.supervisor_reset_fn())
            except Exception as exc:
                ok_sup = False
                _log.warning("安全监督复位失败", extra={"fields": {"error": str(exc)}})
            self._event("supervisor_reset", ok=ok_sup)
        reset_estop = getattr(self.estop, "reset", None)
        if callable(reset_estop):
            reset_estop()
        return self.boot()

    def relocalize(self, pose: Pose2D) -> bool:
        loc = self.agent.localizer
        if loc is None:
            return False
        loc.set_pose(pose)
        ok = bool(loc.relocalize([pose]))
        self._event(
            "relocalize",
            ok=ok,
            x=pose.x_m,
            y=pose.y_m,
            yaw=pose.yaw_rad,
            score=float(loc.last_score),
        )
        return ok

    # ---------------------------------------------------------------- 工作线程

    def _run_task(self, t: Task) -> None:
        with self._lock:
            self.current = t
            t.status, t.started_s = "running", time.time()
        self._set_state(RobotState.WORKING, t.id)
        self._event("task_started", id=t.id, instruction=t.instruction)
        from emb_core.cancel import CancelToken
        from emb_core.tracing import TRACER

        self._cancel = CancelToken()
        span_cm = TRACER.span("task", task_id=t.id, instruction=t.instruction)
        span = span_cm.__enter__()
        soc0 = self._soc_pct()
        sim0 = self._sim_now()
        if self.checkpoint is not None:
            self.checkpoint.write(t.id, t.instruction, holding=self.agent.manip.holding)
        try:
            g = getattr(self.agent, "generalist", None)
            nav = getattr(self.agent, "navigator", None)
            if nav is not None:
                nav.cancel_token = (
                    self._cancel
                )  # 加固 H1：导航中途也能被取消 / 故障打断（不等走完这一段）
            if g is not None:
                g.task_id = t.id
                g.cancel_token = self._cancel
                if t.instruction.startswith("@answer:"):
                    gr = g.answer(t.instruction.split(":", 1)[1])
                else:
                    gr = g.handle(t.instruction)
                t.result = gr.to_dict()
                if gr.clarification is not None:
                    t.status, t.reason = "needs_input", "needs_clarification"
                    self._event(
                        "question",
                        id=t.id,
                        question=gr.clarification.question,
                        options=gr.clarification.options,
                    )
                else:
                    t.status = "succeeded" if gr.success else "failed"
                    t.reason = gr.reason
            else:
                self.mission.stats.clear()
                res = self.mission.run(t.instruction)
                t.status = "succeeded" if res.success else "failed"
                t.reason = res.reason
                t.recoveries = dict(self.mission.stats)
        except Exception as exc:  # 设备异常：任务失败，服务进入 FAULT
            t.status, t.reason = "failed", f"{type(exc).__name__}: {exc}"
            self._fault(f"task_exception: {t.reason}")
        finally:
            nav_end = getattr(self.agent, "navigator", None)
            if nav_end is not None:
                nav_end.cancel_token = None  # 任务外的导航（回充、回家）不受已取消令牌影响
            t.finished_s = time.time()
            if t.reason.startswith("cancelled"):
                t.status = "cancelled"
            span.set(status=t.status, reason=t.reason)
            if t.status == "failed":
                span.fail(t.reason)
            span_cm.__exit__(None, None, None)
            self._m_tasks.inc(status=t.status)
            self._m_task_s.observe(t.finished_s - (t.started_s or t.finished_s), status=t.status)
            if t.status in ("succeeded", "failed"):
                self.slo.task_finished(t.status == "succeeded")
                for alert in self.slo.check():
                    self._event("slo_alert", **alert)
            g2 = getattr(self.agent, "generalist", None)
            if g2 is not None:
                from emb_apps.generalist import save_learning

                save_learning(g2)
            if self.checkpoint is not None:
                # 手里还拿着东西（失败 / 取消中途）→ 保留检查点里的 holding，重启后会提示；否则清除
                held = {k: v for k, v in self.agent.manip.holding.items() if v}
                if held:
                    self.checkpoint.write(t.id, t.instruction, -1, "ended_holding", held)
                else:
                    self.checkpoint.clear()
            self._learn_energy(t, soc0, sim0)
            with self._lock:
                self.current = None
                self.history.append(t)
            self._event(
                "task_finished",
                id=t.id,
                instruction=t.instruction,
                status=t.status,
                reason=t.reason,
                recoveries=t.recoveries,
                explanation=explain(t.reason).to_dict() if t.status == "failed" else None,
            )
        if self.state is RobotState.WORKING:
            self._set_state(RobotState.PAUSED if self._paused else RobotState.IDLE, "task_done")

    # ---------------------------------------------------------------- 能耗（产品待办 P17）

    def _soc_pct(self) -> float | None:
        b = self.agent.battery
        try:
            return None if b is None else float(b.soc()) * 100.0
        except Exception:
            return None

    def _sim_now(self) -> float:
        try:
            return float(self.agent.session.clock.now_s())
        except Exception:
            return time.time()

    def _learn_energy(self, t: Task, soc0: float | None, sim0: float) -> None:
        soc1 = self._soc_pct()
        if self.energy is None or soc0 is None or soc1 is None or t.status != "succeeded":
            return
        plan = (t.result or {}).get("plan") or []
        n_manip = sum(
            1
            for s in plan
            if s.get("skill") in ("pick_object", "place_on", "pick_bimanual", "handover")
        )
        n_nav = sum(1 for s in plan if s.get("skill") in ("navigate_to", "go_home", "look_at"))
        # 路程未知时按每次导航 3 m 估计（客餐厅典型值）；电量增加（在充电）不学习
        self.energy.update(3.0 * n_nav, n_manip, max(1.0, self._sim_now() - sim0), soc0 - soc1)

    def energy_ok(self, instruction: str) -> tuple[bool, str]:
        """做这条任务前电量够不够（不够 → 先回充）。没有能耗模型或电量数据时总是 True。"""
        soc = self._soc_pct()
        if self.energy is None or soc is None:
            return True, ""
        n_manip = 2 if any(k in instruction for k in ("放", "拿", "搬", "递", "扔")) else 0
        need = self.energy.estimate(9.0, n_manip, 120.0)
        if instruction.startswith(("收拾", "把所有", "所有")):
            need *= 3
        if self.energy.enough(soc, need, 5.0):
            return True, ""
        return False, f"预计需要 {need:.0f}% 电量，当前 {soc:.0f}%"

    def _force_recharge(self) -> None:
        b = self.agent.battery
        if b is None or b.charging:
            return
        self._do_recharge()

    def _maybe_recharge(self) -> None:
        b = self.agent.battery
        if b is None or b.charging or float(b.soc()) >= self.idle_recharge_soc:
            return
        self._do_recharge()

    def _do_recharge(self) -> None:
        b = self.agent.battery
        self._set_state(RobotState.CHARGING, f"soc {b.soc():.0%}")
        try:
            r = self.mission.charge()
            if not r.ok:
                self._fault(f"recharge_failed: {r.reason}")
                return
        except Exception as exc:
            self._fault(f"recharge_exception: {exc}")
            return
        self._set_state(RobotState.IDLE, "charged")

    def _check_routines(self) -> None:
        """例行任务：到点入队（故障 / 接管期间不入队，由调度器按错过规则处理）。"""
        if self.scheduler is None or time.monotonic() - self._last_routine_check < 30.0:
            return
        self._last_routine_check = time.monotonic()
        if self.takeover is not None and self.takeover.active:
            return
        for r in self.scheduler.due():
            try:
                t = self.submit(r.instruction, owner=f"routine:{r.id}")
                self._event("routine_fired", id=r.id, task=t.id, instruction=r.instruction)
            except PlanningError as exc:
                self._event("routine_skipped", id=r.id, instruction=r.instruction, reason=str(exc))
        while self.scheduler.skipped:
            rid, slot = self.scheduler.skipped.pop(0)
            r = self.scheduler.routines.get(rid)
            self._event(
                "routine_skipped",
                id=rid,
                slot=slot,
                instruction=r.instruction if r else "",
                reason="missed",
            )

    def _worker(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.5)
            self._wake.clear()
            if self.state in (RobotState.FAULT, RobotState.BOOTING):
                continue
            if self.takeover is not None and self.takeover.active:
                continue  # 远程接管期间：不执行队列、不回充
            try:
                self._check_routines()
            except Exception as exc:
                _log.warning("例行任务检查失败", extra={"fields": {"error": str(exc)}})
            with self._lock:
                paused = self._paused
                t = self.queue.popleft() if (self.queue and not paused) else None
            if t is not None:
                ok_e, why_e = (
                    self.energy_ok(t.instruction)
                    if not t.instruction.startswith("@")
                    else (True, "")
                )
                if not ok_e:
                    # 电量不够做完：任务放回队首，先回充（充满后继续）
                    with self._lock:
                        self.queue.appendleft(t)
                    self._event("low_battery", id=t.id, reason=why_e)
                    self._force_recharge()
                    continue
                self._run_task(t)
                continue
            if self.state is RobotState.IDLE:
                self._maybe_recharge()

    def _accumulate_map(self) -> None:
        """长期建图：定位可信时把激光与静态地图的差异累计成证据；有持久变化时通知操作员确认。"""
        mu, a = self.map_updater, self.agent
        if (
            mu is None
            or a.localizer is None
            or self.state not in (RobotState.IDLE, RobotState.WORKING)
        ):
            return
        scan = getattr(a.navigator, "scan", None)  # 导航器的激光源：() -> (angles, ranges)
        if not callable(scan):
            return
        p = a.navigator.pose()
        angles, ranges = scan()
        mu.accumulate((p.x_m, p.y_m, p.yaw_rad), angles, ranges, float(a.localizer.last_score))
        if mu.scans_used % 600 == 0:
            n = len(mu.proposal())
            if n:
                self._event("map_change", cells=n)

    def _monitor(self) -> None:
        while not self._stop.is_set():
            time.sleep(self._health_period)
            hb = getattr(self.agent, "heartbeat", None)
            if hb is not None:
                hb.beat()  # 空闲时由健康监控线程驱动业务心跳（安全监督 G1）
            if self.state is RobotState.BOOTING:
                continue
            try:
                self._accumulate_map()
                if self.ota is not None and self.ota.check_timeout() == "rolled_back":
                    self._event("ota", note="新版本待确认超时，已回滚")
            except Exception as exc:
                _log.warning("后台维护失败", extra={"fields": {"error": str(exc)}})
            issues = self.health.run()
            if self.resources is not None:
                try:
                    issues += [
                        HealthIssue(i["severity"], i["source"], i["message"])
                        for i in self.resources.check()
                    ]
                except Exception as exc:
                    issues.append(HealthIssue("warning", "host", f"资源检查失败：{exc}"))
            if self.maintenance is not None:  # 产业级清单 1.10：预测性维护（只报 warning，不停机）
                try:
                    now = time.time()
                    self.maintenance.sample(dict(self.agent.session.robot.arms), now)
                    issues += [
                        HealthIssue(i["severity"], i["source"], i["message"])
                        for i in self.maintenance.issues(now)
                    ]
                except Exception as exc:
                    _log.warning("预测性维护采样失败", extra={"fields": {"error": str(exc)}})
            with self._lock:
                self.issues = issues
            crit = [i for i in issues if i.severity == "critical"]
            if crit and self.state is not RobotState.FAULT:
                self._fault("; ".join(f"{i.source}: {i.message}" for i in crit))

    def _arm_guard_loop(self) -> None:
        """手臂工作区监测（产品待办 P2）：工作中按 arm_guard_hz 更新降速；不在工作时恢复倍率。"""
        active = False
        period = 1.0 / max(1.0, float(self.arm_guard_hz))
        while not self._stop.is_set():
            time.sleep(period)
            g = self.arm_guard
            if g is None:
                continue
            working = self.state is RobotState.WORKING or (
                self.takeover is not None and self.takeover.active
            )
            try:
                if working:
                    g.step()
                    active = True
                elif active:
                    g.release()
                    active = False
            except Exception as exc:
                # 检测本身失败：保守处理 —— 手臂降到最低速度（不是放开），并记录
                try:
                    g._apply(0.2)
                except Exception:
                    pass
                _log.warning("手臂工作区检测失败", extra={"fields": {"error": str(exc)}})

    def start(self) -> None:
        loops = [(self._worker, "robot-worker"), (self._monitor, "robot-health")]
        if self.arm_guard is not None:
            loops.append((self._arm_guard_loop, "robot-arm-guard"))
        for fn, name in loops:
            th = threading.Thread(target=fn, name=name, daemon=True)
            th.start()
            self._threads.append(th)

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        for th in self._threads:
            th.join(timeout=2.0)

    # ---------------------------------------------------------------- 查询

    def readiness(self) -> tuple[bool, str]:
        """就绪（迭代 v46）：能接新任务吗。存活探针只看进程；就绪还要求不在开机 / 故障、没有 critical 健康问题、
        安全监督未锁存。返回 (是否就绪, 原因代号)——原因只给代号，不给内部细节（探针接口不鉴权）。"""
        if self.state is RobotState.BOOTING:
            return False, "booting"
        if self.state is RobotState.FAULT:
            return False, "fault"
        if any(i.severity == "critical" for i in self.issues):
            return False, "critical_issue"
        sup = self._supervisor_status()
        if sup and sup.get("latched"):
            return False, "supervisor_latched"
        return True, "ok"

    def _assembly_drift(self) -> dict[str, list[str]] | None:
        fn = self.assembly_drift_fn
        if fn is None:
            return None
        try:
            return {k: list(v) for k, v in fn().items()}
        except Exception as exc:  # 查询失败不影响 /status
            return {"error": [str(exc), ""]}

    def _capabilities(self) -> list[dict[str, Any]] | None:
        if not self.capability_catalog or not self.assembly_manifest:
            return None
        from emb_apps.capabilities import available

        return available(self.capability_catalog, self.assembly_manifest)

    def _supervisor_status(self) -> dict[str, Any] | None:
        fn = self.supervisor_status_fn
        if fn is None:
            return None
        try:
            return dict(fn())
        except Exception as exc:
            return {"error": str(exc)}

    def status(self) -> dict[str, Any]:
        a = self.agent
        pose: dict[str, Any] | None = None
        try:
            p = a.navigator.pose()
            pose = {"x_m": round(p.x_m, 3), "y_m": round(p.y_m, 3), "yaw_rad": round(p.yaw_rad, 3)}
        except Exception as exc:
            pose = {"error": str(exc)}
        bat: dict[str, Any] | None = None
        if a.battery is not None:
            try:
                bat = {
                    "soc": round(float(a.battery.soc()), 3),
                    "voltage": round(float(a.battery.voltage()), 2),
                    "charging": bool(a.battery.charging),
                }
            except Exception as exc:
                bat = {"error": str(exc)}
        with self._lock:
            return {
                "state": self.state.value,
                "fault": self.fault_reason,
                "paused": self._paused,
                "current": self.current.to_dict() if self.current else None,
                "queue": [t.to_dict() for t in self.queue],
                "recent": [t.to_dict() for t in list(self.history)[-10:]],
                "pose": pose,
                "localization_score": round(float(a.localizer.last_score), 3)
                if a.localizer
                else None,
                "battery": bat,
                "holding": {k: v for k, v in a.manip.holding.items() if v},
                "issues": [
                    {**i.__dict__, "explanation": explain(f"{i.source}: {i.message}").to_dict()}
                    for i in self.issues
                ],
                "fault_explanation": explain(self.fault_reason).to_dict()
                if self.fault_reason
                else None,
                "event_seq": self._event_seq,
                "slo": self.slo.snapshot(),
                "localization_confidence": getattr(a.localizer, "confidence", None)
                if a.localizer
                else None,
                "localization_guarded": getattr(a.localizer, "guarded_count", None)
                if a.localizer
                else None,  # v28
                # 装配清单（emb_apps.assembly）：与评测报告的 manifest.json 逐项对比
                "assembly": getattr(self, "assembly_manifest", None),
                # 迭代 v17：运行中挂载与装配基线的差异（空 = 一致）；诊断包 status.json 随之带上
                "assembly_drift": self._assembly_drift(),
                "assembly_fingerprint": self.assembly_fingerprint,  # 迭代 v22
                "capabilities": self._capabilities(),  # 迭代 v67
                "build": _build_info(),  # 迭代 v44
                "supervisor": self._supervisor_status(),  # 迭代 v24
            }


def _build_info() -> dict[str, Any]:
    try:
        from emb_apps.build_info import build_info

        return dict(build_info())
    except Exception as exc:  # 诊断路径不能因为取版本号而失败
        return {"error": str(exc)}


# ---------------------------------------------------------------- HTTP API（实现见 http_api.py）


def make_http_server(
    service: RobotService,
    host: str = "127.0.0.1",
    port: int = 8080,
    token: str = "",
    accounts: Any = None,
    ssl_context: Any = None,
) -> ThreadingHTTPServer:
    from emb_apps.http_api import make_http_server as _make

    return _make(service, host, port, token, accounts, ssl_context)
