"""整机单一装配入口（docs/history/integration-readiness-todo.md P0）。

评测、长稳、上电验收、ROS 桥接、常驻服务**都经过这里**，挂载顺序只在这一处：

    build_agent → 融合定位 → 安全监督 → 人群/地面感知 → 导航质量 → 局部控制器 → 控制栈 → SSM → 回充对准
    → 机械臂时间参数化 / 轨迹容差 → 通用智能体（学习、多楼层、学习抓取、飞行记录）→ 遥测 → 任务层 → 服务

`profile` 只决定**是否启动**后台线程与服务对象，不决定挂载了什么：

| profile | 监督线程 / 心跳线程 | MissionAgent | RobotService + 产品层 | 学习 / 飞行记录默认 |
|---|---|---|---|---|
| service | 启动 | 有 | 有（HTTP 由调用方启动） | 开 |
| ros     | 启动（心跳由桥接节点周期驱动） | 有 | 无 | 开 |
| eval / soak | 不启动（监督方仍做指令复核，不做心跳超时） | 有 | 无 | 关（试验之间不带状态） |

`Assembly.manifest()` 列出每个组件是否启用、配置来源和降级原因；服务 `/status`、诊断包、评测报告都写入它，
用来逐项核对"评测的就是上线的"。
"""

from __future__ import annotations

import datetime as _dt
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROFILES = ("service", "eval", "soak", "ros")
_PATH_DETAIL = ("telemetry",)  # detail 是运行时路径的组件：不进指纹


def manifest_fingerprint(manifest: list[dict[str, Any]]) -> str:
    """清单 → 12 位十六进制指纹（迭代 v22）。顺序无关（按名字排序）。"""
    import hashlib
    import json

    rows = sorted(
        (
            str(e["name"]),
            bool(e.get("enabled")),
            str(e.get("source", "")),
            "" if e["name"] in _PATH_DETAIL else str(e.get("detail", "")),
        )
        for e in manifest
    )
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


IMU_ERROR_WARN = 10  # 迭代 v15：陀螺仪连续读失败多少次告警


@dataclass
class AssemblyOptions:
    """命令行 / 工具可调的装配选项（配置文件之外的开关）。None 表示按 profile 取默认值。"""

    fused_localizer: bool = True
    supervisor: bool = True
    safety_socket: str = ""
    supervisor_heartbeat_timeout_s: float = 2.0
    generalist: bool = False
    llm_url: str = ""
    llm_model: str = ""
    learning: bool | None = None  # attach_learning（抓法历史、长期记忆、数据引擎）
    flight_recorder: bool | None = None
    telemetry: str | Path | None = (
        None  # 遥测路径；None：service 用带时间戳的默认路径，其他 profile 不挂
    )
    data_dir: Path | None = None  # None：$EMB_DATA_DIR 或 outputs
    # 仅 service
    token: str = ""
    version: str = "dev"
    skip_self_check: bool = False
    initial_pose: Any = None  # Pose2D | None
    reset_to_home: bool = True  # 仿真：复位到 places.home
    validate_config: bool = True  # 装配前按 emb_core.schema.NAV 校验（未知段 / 类型错误直接报错）
    threads: bool | None = (
        None  # 迭代 v37：是否启动监督 / 心跳线程；None = 按 profile（service / ros 启动）
    )
    check_hardware: bool = True  # 迭代 v50：导航限速不得超过硬件描述的整机限值


@dataclass
class ManifestEntry:
    name: str
    enabled: bool
    source: str  # 配置来源，例如 nav.local_planner / 默认 / profile / 命令行
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "source": self.source,
            "detail": self.detail,
        }

    def render(self) -> str:
        s = f"{self.name}: {'on' if self.enabled else 'off'}（{self.source}）"
        return f"{s} {self.detail}" if self.detail else s


@dataclass
class Assembly:
    session: Any
    profile: str
    agent: Any
    estop: Any
    generalist: Any = None
    mission: Any = None
    service: Any = None
    product: dict[str, Any] = field(default_factory=dict)
    telemetry: Any = None
    gyro: Any = None  # emb_hal.imu.GyroYawIntegrator（有 IMU 时）
    heartbeat: Any = None
    supervisor: Any = None
    localizer: Any = None
    effective: dict[str, Any] = field(default_factory=dict)
    nav_cfg: dict[str, Any] = field(default_factory=dict)
    baseline: dict[str, str] = field(default_factory=dict)
    config_hashes: dict[str, str] = field(
        default_factory=dict
    )  # 迭代 v48：文件路径 → 启动时内容哈希
    entries: list[ManifestEntry] = field(default_factory=list)
    _closers: list[Callable[[], None]] = field(default_factory=list)

    def manifest(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.entries]

    def fingerprint(self) -> str:
        """装配指纹（迭代 v22）：同一指纹 = 同一套挂载（开关、来源、关键参数）。路径类 detail 不参与。"""
        return manifest_fingerprint(self.manifest())

    def render_manifest(self) -> str:
        return "\n".join(f"  - {e.render()}" for e in self.entries)

    def enabled(self, name: str) -> bool:
        return any(e.name == name and e.enabled for e in self.entries)

    # ---------------------------------------------------------------- 迭代 v8：运行时清单守护

    def snapshot(self) -> dict[str, str]:
        """从运行中的对象读出关键挂载点指纹（只读）。与 manifest 不同：这里反映**现在**实际接着的东西。"""
        nav = self.agent.navigator
        robot = self.session.robot

        def kind(x: Any) -> str:
            return "none" if x is None else type(x).__name__

        def label(f: Any) -> str:  # 函数用函数名（monitor / _Smooth 实例用类名）
            return str(getattr(f, "__name__", type(f).__name__))

        return {
            "cmd_filters": ",".join(label(f) for f in list(getattr(nav, "cmd_filters", []) or [])),
            "speed_hooks": str(len(list(getattr(nav, "speed_hooks", []) or []))),
            "obstacle_hooks": str(len(list(getattr(nav, "obstacle_hooks", []) or []))),
            "local_planner": kind(getattr(nav, "local_planner", None)),
            "global_planner": kind(getattr(nav, "global_planner", None)),
            "path_check": kind(getattr(nav, "path_check", None)),
            "path_hook": kind(getattr(nav, "path_hook", None)),
            "recovery": kind(getattr(nav, "recovery", None)),
            "localizer": kind(getattr(self.agent, "localizer", None)),
            "robot": type(robot).__name__,
        }

    def supervisor_status(self) -> dict[str, Any]:
        """安全监督状态（迭代 v24）：锁存与原因、被拒指令数、心跳距今。没有监督方时 `mode = off`。"""
        import time as _t

        robot = self.session.robot
        rejected = int(getattr(robot, "rejected", 0)) if hasattr(robot, "rejected") else None
        sup = self.supervisor
        if sup is not None:
            st = sup.state
            age = _t.monotonic() - st.last_heartbeat_s
            return {
                "mode": "in_process",
                "latched": bool(st.latched),
                "reasons": list(st.reasons),
                "rejected_commands": int(st.rejected_commands),
                "heartbeat_age_s": round(age, 2) if age != float("inf") else None,
                "supervised_rejected": rejected,
            }
        link = getattr(self.heartbeat, "link", None)
        if link is not None:
            latched, reasons = link.latched()
            return {
                "mode": "process",
                "latched": bool(latched),
                "reasons": list(reasons),
                "supervised_rejected": rejected,
            }
        return {"mode": "off"}

    def mark_baseline(self) -> None:
        self.baseline = self.snapshot()

    # ---------------------------------------------------------------- 迭代 v48：配置文件变更提示

    def record_config_files(self, root: Path, nav_name: str) -> None:
        """记录 extends 链上每个导航配置文件的内容哈希（装配时调用；失败不影响装配）。"""
        import hashlib

        try:
            from emb_core.config import nav_chain

            names = [n for n, _ in nav_chain(root, nav_name)]
        except Exception:
            return
        for n in names:
            p = Path(root) / "nav" / f"{n}.yaml"
            try:
                self.config_hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
            except OSError:
                continue

    def changed_configs(self) -> list[str]:
        import hashlib

        out = []
        for path, h in self.config_hashes.items():
            p = Path(path)
            try:
                now = hashlib.sha256(p.read_bytes()).hexdigest()
            except OSError:
                now = "missing"
            if now != h:
                out.append(p.name)
        return sorted(out)

    def drift(self) -> dict[str, tuple[str, str]]:
        """与装配完成时的基线不同的挂载点：{名字: (装配时, 现在)}。没有基线时为空。"""
        if not self.baseline:
            return {}
        now = self.snapshot()
        return {k: (v, now.get(k, "")) for k, v in self.baseline.items() if now.get(k, "") != v}

    def health_check(self) -> list[Any]:
        """给 `RobotService.health.checks`：有漂移 → warning（不停机，提示"运行中的机器人与装配清单不一致"）。"""
        from emb_apps.health import HealthIssue

        out: list[Any] = []
        d = self.drift()
        if d:
            items = "；".join(f"{k}: {a} → {b}" for k, (a, b) in sorted(d.items()))
            out.append(HealthIssue("warning", "assembly", f"运行中挂载与装配清单不一致：{items}"))
        # 迭代 v48：配置文件在启动后被改了（不热加载，只提示需要重启）
        changed = self.changed_configs()
        if changed:
            out.append(
                HealthIssue(
                    "warning",
                    "config",
                    "导航配置已修改但未生效（需要重启服务）：" + "、".join(changed),
                )
            )
        # 迭代 v15：IMU 连续读失败 → 告警（航向已静默回退轮速）
        g = self.gyro
        if g is not None and int(getattr(g, "consecutive_errors", 0)) >= IMU_ERROR_WARN:
            out.append(
                HealthIssue(
                    "warning",
                    "imu",
                    f"陀螺仪连续读取失败 {g.consecutive_errors} 次，航向已回退轮速"
                    f"（{getattr(g, 'last_error', '')}）",
                )
            )
        return out

    def reset_pose(self, pose: Any) -> None:
        """评测复位后同步定位器（融合定位的 EKF 不能沿用上一次试验的状态）。"""
        loc = getattr(self.agent, "localizer", None)
        if loc is not None:
            loc.set_pose(pose)

    def shutdown(self, reason: str = "shutdown") -> list[str]:
        """安全停机（迭代 v45）：**先让机器人停下，再停软件，最后才允许断设备**。返回执行过的步骤（日志 / 测试用）。

        1. 底盘零速（`stop`）——即使后面的步骤出错，机器人也已经不动；
        2. 软件急停（锁存各臂安全链与底盘过滤：停机过程中任何残留指令都被拦下）；
        3. 停服务线程与心跳 / 监督线程（`close()`）。
        断开设备由调用方随后 `session.close()` 完成（它会先 disconnect 再释放）。每步失败都记录并继续。
        """
        done: list[str] = []
        base = getattr(self.session.robot, "base", None)
        try:
            if base is not None:
                base.stop()
            done.append("base_stop")
        except Exception as exc:
            done.append(f"base_stop_failed: {exc}")
        try:
            self.estop.trigger(reason)
            done.append("estop")
        except Exception as exc:
            done.append(f"estop_failed: {exc}")
        self.close()
        done.append("threads_stopped")
        return done

    def close(self) -> None:
        """停止装配启动的后台线程（不断开设备；设备由 session.close() 释放）。可重复调用。"""
        while self._closers:
            fn = self._closers.pop()
            try:
                fn()
            except Exception:
                pass


def _src(cfg: Mapping[str, Any], key: str, prefix: str = "nav") -> str:
    return f"{prefix}.{key}" if key in cfg else "默认"


def assemble(
    session: Any,
    cfg: Mapping[str, Any],
    nav_cfg: Mapping[str, Any],
    root: Path,
    profile: str = "service",
    options: AssemblyOptions | None = None,
    self_check: Callable[[], tuple[bool, str]] | None = None,
) -> Assembly:
    """按固定顺序装配整机。`session.robot` 需已 `connect()`；失败时已启动的线程会被停止后再抛出。"""
    if profile not in PROFILES:
        raise ValueError(f"未知 profile：{profile}（{' / '.join(PROFILES)}）")
    o = options or AssemblyOptions()
    threads = profile in ("service", "ros") if o.threads is None else bool(o.threads)
    persistent = profile in ("service", "ros")
    data_dir = (
        Path(o.data_dir)
        if o.data_dir is not None
        else Path(os.environ.get("EMB_DATA_DIR", "outputs"))
    )

    from emb_apps.humanoid import build_agent

    if o.validate_config:
        from emb_core.schema import PRODUCT, check_nav, require

        check_nav(nav_cfg, f"导航配置 nav/{cfg.get('nav', '?')}.yaml ")
        if "product" in cfg:
            require(cfg.get("product"), PRODUCT, "实验配置 product 段")
    hw = _load_hardware(cfg, root) if o.check_hardware else None
    if hw is not None:
        from emb_core.errors import ConfigError
        from emb_core.hardware import check_against_limits

        problems = check_against_limits(hw, dict(nav_cfg.get("follower") or {}))
        if problems:
            raise ConfigError(
                "导航配置超出硬件限值（configs/hardware）：\n  " + "\n  ".join(problems)
            )
    estop = session.make_estop()
    agent = build_agent(session, nav_cfg, root)
    asm = Assembly(
        session=session, profile=profile, agent=agent, estop=estop, nav_cfg=dict(nav_cfg)
    )
    add = asm.entries.append
    if hw is not None:  # 迭代 v50：清单记录硬件版本（同一软件 + 不同结构 = 不同指纹）
        s = hw.summary()
        add(
            ManifestEntry(
                "hardware",
                True,
                _rel_to(hw.source, root.parent) or "configs/hardware",
                f"{s['name']} rev {s['revision']}，{s['total_mass_kg']} kg，{s['arm_dof']} 自由度臂 × 2",
            )
        )
    else:
        add(
            ManifestEntry("hardware", False, "默认", "没有硬件描述（configs/hardware）或已关闭检查")
        )
    try:
        _mount_localization(asm, o, add)
        _mount_supervisor(asm, o, add, threads)
        _mount_navigation(asm, nav_cfg, add)
        _mount_manipulation(asm, nav_cfg, add)
        _mount_generalist(asm, cfg, nav_cfg, root, o, add, data_dir, persistent)
        _mount_telemetry(asm, o, add, profile, data_dir)
        from emb_apps.mission import MissionAgent

        asm.mission = MissionAgent(agent, agent.battery)
        add(ManifestEntry("mission", True, "默认"))
        asm.effective = {
            "profile": profile,
            "experiment": dict(cfg),
            "nav": dict(nav_cfg),
            "options": {
                k: (str(v) if isinstance(v, Path) else v)
                for k, v in o.__dict__.items()
                if k != "token"
            },
        }
        if profile == "service":
            _mount_service(asm, cfg, nav_cfg, root, o, add, self_check)
        asm.mark_baseline()
        asm.effective["assembly_fingerprint"] = asm.fingerprint()  # 迭代 v22
        if cfg.get("nav"):
            asm.record_config_files(root, str(cfg["nav"]))  # 迭代 v48
        if asm.service is not None:
            asm.service.health.checks.append(asm.health_check)
            asm.service.assembly_drift_fn = asm.drift  # 迭代 v17：/status.assembly_drift、诊断包
            asm.service.assembly_manifest = (
                asm.manifest()
            )  # 最终清单（含 robot_service / building_gateway）
            asm.service.assembly_fingerprint = asm.fingerprint()
            asm.service.supervisor_status_fn = asm.supervisor_status  # 迭代 v24
            if asm.supervisor is not None:  # 阶段 A′：/reset 一并解除监督锁存
                _sup = asm.supervisor
                asm.service.supervisor_reset_fn = lambda: bool(_sup.reset("", time.monotonic()))
    except BaseException:
        asm.close()
        raise
    return asm


# ---------------------------------------------------------------- 各段挂载（顺序即 assemble 中的调用顺序）


def _mount_localization(
    asm: Assembly, o: AssemblyOptions, add: Callable[[ManifestEntry], None]
) -> None:
    agent, session = asm.agent, asm.session
    if agent.localizer is None:
        add(
            ManifestEntry(
                "fused_localizer", False, "nav.localization", "没有激光定位器（里程计即位姿）"
            )
        )
        return
    if not o.fused_localizer:
        add(ManifestEntry("fused_localizer", False, "命令行 --no-fused-localizer"))
        return
    from emb_mapping.fused_localizer import FusedLocalizer

    gyro = None
    imu = _robot_imu(session)
    if imu is not None:
        from emb_hal.imu import GyroYawIntegrator

        gyro = GyroYawIntegrator(imu, online_bias=True)  # 迭代 v26：静止时在线估计零偏
        asm.gyro = gyro
    output = str(dict(asm.nav_cfg.get("localization") or {}).get("output", "match"))
    agent.localizer = FusedLocalizer(
        agent.localizer, lambda: session.robot.base.read_state().pose, gyro_dyaw=gyro, output=output
    )
    agent.navigator.pose = agent.localizer.pose2d
    asm.localizer = agent.localizer
    add(
        ManifestEntry(
            "fused_localizer",
            True,
            "nav.localization.output" if output != "match" else "默认",
            (
                "ScanMatch + EKF + 陀螺仪航向"
                if gyro is not None
                else "ScanMatch + EKF（无 IMU：航向用轮速）"
            )
            + f"；输出 {output}",
        )
    )


def _rel_to(path: str, base: Path) -> str:
    """清单里写相对仓库根的路径：绝对路径随仓库位置变化，会让装配清单与基线误报不同。"""
    if not path:
        return ""
    p = Path(path).resolve()
    b = base.resolve()
    return p.relative_to(b).as_posix() if p.is_relative_to(b) else str(path)


def _load_hardware(cfg: Mapping[str, Any], root: Path) -> Any:
    """实验配置 `robot.hardware`（名字）→ `configs/hardware/<名>.yaml`；没有该键时用 `wheeled_humanoid`。
    文件不存在返回 None（其他机型 / 测试替身不受影响）。"""
    from emb_core.hardware import HardwareSpec, default_spec_path

    name = str(dict(cfg.get("robot") or {}).get("hardware", "wheeled_humanoid"))
    p = default_spec_path(root, name)
    return HardwareSpec.load(p) if p.is_file() else None


def _robot_imu(session: Any) -> Any:
    from emb_core.devices import unwrap

    return getattr(
        unwrap(session.robot, until=lambda r: getattr(r, "imu", None) is not None), "imu", None
    )


def _mount_supervisor(
    asm: Assembly, o: AssemblyOptions, add: Callable[[ManifestEntry], None], threads: bool
) -> None:
    if not o.supervisor:
        add(ManifestEntry("safety_supervisor", False, "命令行 --no-supervisor"))
        return
    from emb_safety.supervisor import SafetySupervisor
    from emb_safety.supervisor_link import (
        HeartbeatSender,
        LocalLink,
        SupervisedRobot,
        UdsLink,
        config_from_safety,
    )

    session, agent, estop = asm.session, asm.agent, asm.estop
    link: Any
    if o.safety_socket:
        link = UdsLink(o.safety_socket)
        asm._closers.append(link.close)
        mode = f"独立进程 {o.safety_socket}"
    else:
        sup_cfg = config_from_safety(
            session.safety, heartbeat_timeout_s=o.supervisor_heartbeat_timeout_s
        )
        sup = SafetySupervisor(sup_cfg, hold=lambda: estop.trigger("safety_supervisor"))
        asm.supervisor = sup
        link = LocalLink(sup)
        mode = "进程内"
    heartbeat = HeartbeatSender(link)
    if threads and asm.supervisor is not None:
        import time as _t

        sup_ = asm.supervisor
        # 阶段 A′ 实测：监督方初始"最后心跳"为 -inf，看门狗第一拍就会以 heartbeat_lost 锁存并触发急停。
        # 先送一拍心跳再启动看门狗：之后由业务（健康线程 / 控制循环）负责心跳，超时语义不变
        heartbeat.beat()
        link.heartbeat(1)
        stop = threading.Event()

        def _loop() -> None:
            while not stop.wait(0.05):
                sup_.step(_t.monotonic())

        threading.Thread(target=_loop, name="safety-supervisor", daemon=True).start()
        asm._closers.append(stop.set)
    session.robot = SupervisedRobot(session.robot, link, heartbeat)
    agent.manip.robot = session.robot
    if threads:
        heartbeat.start()
        asm._closers.append(heartbeat.stop)
        # 空闲时没有控制循环读观测：服务健康监控线程 / ROS 桥接定时器也驱动业务心跳；
        # 它们都卡住 → 心跳停止 → 监督锁存
        agent.heartbeat = heartbeat
        detail = f"{mode}，心跳超时 {o.supervisor_heartbeat_timeout_s:g} s"
    else:
        detail = f"{mode}，只做指令复核（{asm.profile} 不启动心跳看门狗）"
    asm.heartbeat = heartbeat
    add(ManifestEntry("safety_supervisor", True, "默认", detail))


def _mount_navigation(
    asm: Assembly, nav_cfg: Mapping[str, Any], add: Callable[[ManifestEntry], None]
) -> None:
    from emb_apps import nav_awareness as na

    agent, session = asm.agent, asm.session
    nav = agent.navigator
    has_scan = nav.scan is not None
    # 人群 / 地面风险感知：只收紧速度
    aw = nav_cfg.get("awareness", {"people": True, "terrain": not session.is_sim})
    src = _src(nav_cfg, "awareness")
    if aw:
        got = na.attach_nav_awareness(agent, aw if isinstance(aw, Mapping) else {})
        awd = dict(aw) if isinstance(aw, Mapping) else {}
        for k, why in (("people", "缺少激光"), ("terrain", "缺少头部相机或相机外参")):
            want = bool(awd.get(k, True))
            add(
                ManifestEntry(
                    f"awareness.{k}",
                    k in got,
                    src,
                    "" if (k in got or not want) else f"降级：{why}",
                )
            )
    else:
        add(ManifestEntry("awareness", False, src))
    # 路径平滑 + 恢复行为 + 定位丢失保护
    nq = nav_cfg.get("nav_quality", {"smooth": True, "recovery": True})
    src = _src(nav_cfg, "nav_quality")
    if nq:
        got = na.attach_nav_quality(agent, nq if isinstance(nq, Mapping) else {})
        for k in ("smooth", "recovery", "localization_guard"):
            add(ManifestEntry(f"nav_quality.{k}", bool(got.get(k)), src))
    else:
        add(ManifestEntry("nav_quality", False, src))
    # 分层代价地图 + 局部控制器
    lpc = dict(nav_cfg.get("local_planner") or {})
    kind = lpc.get("type")
    if kind in ("dwa", "rpp", "mppi", "lqr"):
        got = na.attach_costmap_dwa(agent, lpc)
        add(
            ManifestEntry(
                "local_planner",
                True,
                "nav.local_planner",
                f"{kind}{'，体素层' if got.get('voxel') else ''}",
            )
        )
    else:
        add(ManifestEntry("local_planner", False, _src(nav_cfg, "local_planner"), "纯追踪"))
    # 速度平滑 / 碰撞监控 / 路径检查 / 全局规划插件（默认全关）
    keys = ("velocity_smoother", "collision_monitor", "path_check", "global_planner")
    got = na.attach_control_stack(agent, nav_cfg) if any(nav_cfg.get(k) for k in keys) else {}
    for k in keys:
        want = bool(nav_cfg.get(k))
        on = bool(got.get(k))
        detail = ""
        if k == "global_planner":
            detail = str(got.get(k) or "grid")
            on = bool(got.get(k))
        elif want and not on:
            detail = (
                "降级：缺少激光"
                if k == "collision_monitor"
                else "降级：需要 local_planner（局部代价地图）"
            )
        add(ManifestEntry(k, on, _src(nav_cfg, k), detail))
    # ISO/TS 15066 速度与分离监控
    ssm_cfg = nav_cfg.get("ssm", {})
    if ssm_cfg is False:
        add(ManifestEntry("ssm", False, "nav.ssm"))
    else:
        na.attach_ssm(agent, ssm_cfg if isinstance(ssm_cfg, Mapping) else {})
        add(
            ManifestEntry(
                "ssm", has_scan, _src(nav_cfg, "ssm"), "" if has_scan else "降级：缺少激光"
            )
        )
    # 充电桩 V 形对准（仿真默认关）
    dk = dict(nav_cfg.get("docking") or {})
    want = bool(dk.get("v_marker", not session.is_sim))
    if want and has_scan:
        na.attach_docking(agent, dk)
    add(
        ManifestEntry(
            "docking.v_marker",
            want and has_scan,
            _src(nav_cfg, "docking"),
            "降级：缺少激光" if want and not has_scan else "",
        )
    )


def _mount_manipulation(
    asm: Assembly, nav_cfg: Mapping[str, Any], add: Callable[[ManifestEntry], None]
) -> None:
    manip = asm.agent.manip
    mcfg = dict(nav_cfg.get("manipulation") or {})
    src = "nav.manipulation" if "manipulation" in nav_cfg else "默认"
    timing = str(mcfg.get("arm_timing", "min_jerk"))
    if timing == "topp":
        manip.motion_timing = "topp"
    add(ManifestEntry("manipulation.arm_timing", True, src, timing))
    if mcfg.get("trajopt", False):
        manip.motion_trajopt = True
    add(ManifestEntry("manipulation.trajopt", bool(mcfg.get("trajopt", False)), src))
    tt = mcfg.get("trajectory_tolerance")
    if isinstance(tt, Mapping):
        manip.trajectory_tolerance = {
            k: float(v) for k, v in tt.items() if k in ("path", "stopped_velocity", "goal_time")
        }
    add(ManifestEntry("manipulation.trajectory_tolerance", isinstance(tt, Mapping), src))
    ft = getattr(asm.session.robot, "ft_sensors", None) or {}
    add(
        ManifestEntry(
            "ft_sensors",
            bool(ft),
            "robot.ft_sensors" if ft else "默认",
            ",".join(sorted(ft)) if ft else "没有力传感器：力控技能报 no_force_sensor",
        )
    )
    # IMU（第三轮 v1）：配置了 robot.imu 且有融合定位时，陀螺仪航向接进 EKF
    imu = _robot_imu(asm.session)
    if imu is None:
        add(
            ManifestEntry(
                "imu", False, "默认", "未配置 robot.imu：航向只用轮速里程计（打滑时误差大）"
            )
        )
    elif asm.gyro is None:
        add(
            ManifestEntry(
                "imu",
                False,
                "robot.imu",
                "降级：已配置但融合定位未启用（无激光定位器或 --no-fused-localizer）",
            )
        )
    else:
        add(
            ManifestEntry(
                "imu", True, "robot.imu", f"{type(imu).__name__} → FusedLocalizer.gyro_dyaw"
            )
        )


def _mount_generalist(
    asm: Assembly,
    cfg: Mapping[str, Any],
    nav_cfg: Mapping[str, Any],
    root: Path,
    o: AssemblyOptions,
    add: Callable[[ManifestEntry], None],
    data_dir: Path,
    persistent: bool,
) -> None:
    if not o.generalist:
        add(ManifestEntry("generalist", False, "命令行（--generalist 开启）"))
        return
    from emb_apps.generalist import attach_learning, build_generalist

    llm = None
    if o.llm_url:
        from emb_task.llm_planner import OpenAICompatibleClient

        llm = OpenAICompatibleClient(o.llm_url, o.llm_model)
    g = build_generalist(asm.agent, nav_cfg, root, llm)
    asm.generalist = g
    add(
        ManifestEntry(
            "generalist", True, "命令行", f"LLM {'已配置' if llm else '未配置（规则规划）'}"
        )
    )
    learning = persistent if o.learning is None else bool(o.learning)
    if learning:
        attach_learning(g, data_dir)
    add(ManifestEntry("generalist.learning", learning, "profile" if o.learning is None else "选项"))
    fl = nav_cfg.get("floors")
    if fl:
        from emb_apps.generalist import FloorNavigator
        from emb_mapping.floors import FloorSet
        from emb_mapping.occupancy import OccupancyGrid

        g.floor_nav = FloorNavigator(
            asm.agent, FloorSet.from_config(fl), lambda p: OccupancyGrid.from_pgm(root / p)
        )
    add(ManifestEntry("floors", bool(fl), _src(nav_cfg, "floors")))
    lp = dict(cfg.get("learned_pick") or {})
    if lp.get("enabled"):
        from emb_apps.generalist import attach_learned_pick

        attach_learned_pick(g, asm.session, root, data_dir, lp)
    add(
        ManifestEntry(
            "learned_pick", bool(lp.get("enabled")), _src(cfg, "learned_pick", "experiment")
        )
    )
    rec = persistent if o.flight_recorder is None else bool(o.flight_recorder)
    if rec:
        from emb_apps.flight_recorder import FlightRecorder

        g.recorder = FlightRecorder(data_dir / "flight_records")
    add(ManifestEntry("flight_recorder", rec, "profile" if o.flight_recorder is None else "选项"))


def _mount_telemetry(
    asm: Assembly,
    o: AssemblyOptions,
    add: Callable[[ManifestEntry], None],
    profile: str,
    data_dir: Path,
) -> None:
    path = o.telemetry
    if path is None and profile == "service":
        path = data_dir / "robot_logs" / f"{_dt.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    if path is None:
        add(ManifestEntry("telemetry", False, "profile"))
        return
    from emb_apps.humanoid import attach_telemetry

    asm.telemetry = attach_telemetry(asm.agent, path)
    add(ManifestEntry("telemetry", True, "选项" if o.telemetry is not None else "默认", str(path)))


def _mount_service(
    asm: Assembly,
    cfg: Mapping[str, Any],
    nav_cfg: Mapping[str, Any],
    root: Path,
    o: AssemblyOptions,
    add: Callable[[ManifestEntry], None],
    self_check: Callable[[], tuple[bool, str]] | None,
) -> None:
    from emb_apps.product import attach_product
    from emb_apps.robot_service import RobotService

    agent, session = asm.agent, asm.session
    init = o.initial_pose
    if session.is_sim and o.reset_to_home:
        # 仿真：把世界复位到 home（真机上机器人在哪就是哪，靠重定位找到自己）
        from emb_apps.humanoid import reset_agent

        init = init or agent.places.get("home")
        if init is not None:
            reset_agent(agent, init)
    service = RobotService(
        agent, asm.mission, asm.estop, self_check or (lambda: (True, "skipped")), initial_pose=init
    )
    map_rel = dict(nav_cfg.get("map") or {}).get("pgm")
    if map_rel:
        service.map_yaml = root / str(map_rel)
    asm.product = attach_product(
        service, {"config_root": str(root), **dict(cfg.get("product") or {})}, o.version, o.token
    )
    fx = getattr(service, "floor_exec", None)
    if fx is None:
        add(
            ManifestEntry(
                "building_gateway",
                False,
                "product.floors.building",
                "未配置多楼层（product.floors）",
            )
        )
    elif not getattr(fx, "gateway_configured", False):
        add(
            ManifestEntry(
                "building_gateway",
                False,
                "product.floors.building",
                "多楼层已配置，未填 building.url：换层需人工按电梯",
            )
        )
    elif getattr(fx, "gateway_connected", False):
        add(
            ManifestEntry(
                "building_gateway",
                True,
                "product.floors.building",
                "客户端已建立（尚未实际呼梯验证连通性）",
            )
        )
    else:
        add(
            ManifestEntry(
                "building_gateway",
                False,
                "product.floors.building",
                f"降级：{getattr(fx, 'gateway_error', '') or '客户端建立失败'}，换层回退为人工按电梯",
            )
        )
    asm.service = service
    try:  # 迭代 v67：能力目录（没有目录文件时跳过）
        from emb_apps.capabilities import load_catalog

        service.capability_catalog = load_catalog(root)
    except Exception:
        service.capability_catalog = None
    service.assembly_manifest = asm.manifest()  # /status 与诊断包读取
    service.effective_config = asm.effective
    asm._closers.append(service.shutdown)
    add(ManifestEntry("robot_service", True, "profile"))
    service.assembly_manifest = asm.manifest()
