"""产品层组装（能力盘点 2026-09-29）：把例行任务、账号、远程接管、通知、OTA、开箱向导、长期建图、
诊断包、语音接到 `RobotService` 上。每一项都可在配置里关掉，缺省时服务行为与以前一致。

配置（实验配置或 `configs/product/<名>.yaml` 的 `product` 段）：

    product:
      data_dir: ${EMB_DATA_DIR}           # 状态文件目录（默认 $EMB_DATA_DIR 或 outputs）
      scheduler: {enabled: true, catch_up_min: 30, quiet_hours: ["22:30", "07:00"]}
      accounts: {enabled: true, session_ttl_h: 12}
      takeover: {enabled: true, ttl_s: 300}
      notify: {inbox: true, webhooks: [{url: https://..., field_map: {...}}], cooldown_s: 300}
      ota: {enabled: false, source: https://..., key_env: EMB_OTA_KEY, confirm_timeout_s: 600}
      onboarding: {enabled: true}
      map_update: {enabled: true, min_hits: 20, min_span_s: 600}
      diagnostics: {auto_upload: false, consent: false}
      voice: {enabled: false, asr_url: http://127.0.0.1:8178/inference, tts_url: http://127.0.0.1:5000/,
              wake_words: [小机, 机器人]}
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from emb_core.log import get_logger

_log = get_logger(__name__)


def _data_dir(cfg: Mapping[str, Any]) -> Path:
    return Path(str(cfg.get("data_dir") or os.environ.get("EMB_DATA_DIR", "outputs")))


def attach_product(
    service: Any, cfg: Mapping[str, Any] | None, version: str = "dev", legacy_token: str = ""
) -> dict[str, Any]:
    """按配置挂载产品组件；返回 `{"accounts": Accounts, "voice": AudioLoop | None}`（HTTP 层与 CLI 需要）。"""
    c = dict(cfg or {})
    d = _data_dir(c)
    out: dict[str, Any] = {"accounts": None, "voice": None}

    sc = dict(c.get("scheduler") or {"enabled": True})
    if sc.get("enabled", True):
        from emb_apps.scheduler import Scheduler

        service.scheduler = Scheduler.load(
            d / "product" / "routines.json", catch_up_min=float(sc.get("catch_up_min", 30.0))
        )
        q = sc.get("quiet_hours")
        if q:
            service.scheduler.quiet_hours = (str(q[0]), str(q[1]))

    ac = dict(c.get("accounts") or {"enabled": True})
    from emb_apps.accounts import Accounts

    acc = Accounts(
        d / "product" / "users.json" if ac.get("enabled", True) else None,
        session_ttl_s=float(ac.get("session_ttl_h", 12.0)) * 3600.0,
        legacy_token=legacy_token,
    )
    acc.on_audit = lambda e: service.agent.emit("audit", **e)
    out["accounts"] = acc

    tk = dict(c.get("takeover") or {"enabled": True})
    if tk.get("enabled", True):
        from emb_apps.takeover import TakeoverController

        service.takeover = TakeoverController(service, float(tk.get("ttl_s", 300.0)))

    nt = dict(c.get("notify") or {"inbox": True})
    from emb_apps.notify import InboxChannel, Notifier, WebhookChannel

    channels: list[Any] = []
    if nt.get("inbox", True):
        service.inbox = InboxChannel()
        channels.append(service.inbox)
    for w in nt.get("webhooks") or []:
        channels.append(
            WebhookChannel(str(w["url"]), str(c.get("robot_id", "robot")), w.get("field_map"))
        )
    if channels:
        quiet = None
        if service.scheduler is not None:

            def quiet() -> bool:
                return bool(service.scheduler._quiet(service.scheduler.clock()))

        service.notifier = Notifier(channels, float(nt.get("cooldown_s", 300.0)), quiet)
        service.notifier.start()
        service.event_listeners.append(service.notifier.on_service_event)

    ot = dict(c.get("ota") or {})
    if ot.get("enabled"):
        key = os.environ.get(str(ot.get("key_env", "EMB_OTA_KEY")), "").encode()
        if not key:
            _log.warning(
                "OTA 已启用但没有验签密钥（环境变量 %s），跳过", ot.get("key_env", "EMB_OTA_KEY")
            )
        else:
            from emb_apps.ota import OtaManager

            service.ota = OtaManager(
                d / "ota",
                version,
                key,
                str(ot["source"]),
                str(ot.get("releases_dir", "/opt/embodied-robot-releases")),
                str(ot.get("link", "/opt/embodied-robot")),
                confirm_timeout_s=float(ot.get("confirm_timeout_s", 600.0)),
            )

    ob = dict(c.get("onboarding") or {"enabled": True})
    if ob.get("enabled", True):
        from emb_apps.onboarding import Onboarding, validate_map, validate_places, validate_surfaces

        service.onboarding = Onboarding(
            d / "product" / "onboarding.json",
            {
                "welcome": lambda _d: (acc.enabled, "" if acc.enabled else "还没有管理员账号"),
                "map": validate_map,
                "places": validate_places,
                "surfaces": validate_surfaces,
            },
        )

    mu = dict(c.get("map_update") or {"enabled": True})
    if mu.get("enabled", True):
        grid = static_grid(service)
        if grid is not None:
            from emb_mapping.map_update import MapUpdateConfig, MapUpdater

            keys = {k: v for k, v in mu.items() if k in MapUpdateConfig.__dataclass_fields__}
            service.map_updater = MapUpdater(grid, MapUpdateConfig(**keys))

    dg = dict(c.get("diagnostics") or {})
    if dg.get("auto_upload") and dg.get("consent"):
        from emb_apps.diagnostics import AutoUploader

        service.uploader = AutoUploader(service, d / "upload_queue", d, True, version)
        service.event_listeners.append(service.uploader.on_service_event)

    vc = dict(c.get("voice") or {})
    if vc.get("enabled"):
        out["voice"] = build_voice(service, vc)

    fl = c.get("floors")
    if fl:
        attach_floors(service, dict(fl), Path(str(c.get("config_root", "configs"))))

    service.product_version = version
    service.product_data_dir = d
    attach_product_gap(service, c, d)
    return out


def attach_product_gap(service: Any, c: Mapping[str, Any], d: Path) -> None:
    """产品待办 2026-09-29（docs/history/product-gap-todo.md）：检查点、资源 / 日志保留、区域、隐私、能耗、配置快照、教物体。

    配置：
        checkpoint: true
        retention: {robot_logs: {max_age_days: 30}, ...}
        zones: true                         # $data/product/zones.json，由控制台编辑
        privacy: true
        energy: true
        config_store: true
        teach: true
    """
    from emb_apps.checkpoint import Checkpoint

    if c.get("checkpoint", True):
        service.checkpoint = Checkpoint(d / "product" / "checkpoint.json")

    from emb_apps.resources import ResourceMonitor
    from emb_data.retention import apply_rules, rules_from_config

    rules = rules_from_config(c.get("retention"))

    def cleanup() -> None:
        removed = apply_rules(d, rules)
        if removed:
            service._event("retention", removed=len(removed))

    from emb_apps.resources import resource_config_from

    # 阶段 A′：product.host_resources 可覆盖阈值（例如开发机 CPU 常年 85°C+）；缺省 = ResourceConfig 默认值
    service.resources = ResourceMonitor(
        d,
        config=resource_config_from(c.get("host_resources")),
        threads=service._threads,
        on_disk_low=cleanup,
    )
    service.retention_cleanup = cleanup

    if c.get("zones", True):
        from emb_mapping.zones import ZoneSet

        service.zones = ZoneSet.load(d / "product" / "zones.json")
        service.agent.zones = (
            service.zones
        )  # 局部代价地图的禁行 / 慢行层按需读取（nav_awareness.attach_costmap_dwa）
        if service.zones.zones:
            try:
                from emb_apps.nav_awareness import attach_zones

                attach_zones(service.agent, service.zones)
            except Exception as exc:  # 没有规划器（单臂实验）时跳过
                _log.warning("区域规则未生效：%s", exc)

    if c.get("privacy", True):
        from emb_apps.privacy import PrivacyGuard

        service.privacy = PrivacyGuard(
            d / "product" / "privacy.json",
            service.zones,
            on_change=lambda m: service._event("privacy", mode=m),
        )
        g = getattr(service.agent, "generalist", None)
        if g is not None:
            g.privacy = service.privacy

    if c.get("energy", True):
        from emb_apps.energy import EnergyModel

        service.energy = EnergyModel.load(d / "product" / "energy.json")

    if c.get("config_store", True):
        from emb_core.config_store import ConfigStore

        service.config_store = ConfigStore(d / "product" / "config_history")
        try:
            service.config_store.snapshot(
                dict(c), "boot", f"version {getattr(service, 'product_version', '')}"
            )
        except (OSError, TypeError, ValueError) as exc:
            _log.warning("配置快照失败：%s", exc)

    g = getattr(service.agent, "generalist", None)
    if c.get("teach", True) and g is not None:
        from emb_apps.teach import TeachSession

        det = getattr(g.detector, "segmenter", None)
        if det is not None:
            service.teach = TeachSession(g.detector.catalog, det.candidates)
    if g is not None and getattr(service, "voice", None) is not None:
        g.announce = service.voice.tts.speak

    ag = c.get("arm_guard", True)
    if ag:
        a = service.agent
        if (
            a.session.robot.cameras.get("head") is not None
            and a.frames is not None
            and a.manip.arms
        ):
            from emb_apps.arm_guard import ArmGuard
            from emb_safety.arm_zone import ArmZoneConfig

            opts = dict(ag) if isinstance(ag, Mapping) else {}
            keys = {k: v for k, v in opts.items() if k in ArmZoneConfig.__dataclass_fields__}
            service.arm_guard = ArmGuard(
                a,
                ArmZoneConfig(**keys),
                int(opts.get("stride", 4)),
                on_block=lambda d: service._event("arm_zone_block", nearest_m=round(d, 3)),
            )
            service.arm_guard_hz = float(opts.get("hz", 8.0))

    # 企业待办 E1 / E2 / E10
    if c.get("audit", True):
        from emb_apps.audit import AuditLog

        service.audit = AuditLog(d / "audit")
    if c.get("ratelimit", True):
        from emb_apps.ratelimit import RateLimiter

        service.ratelimiter = RateLimiter()
    subs = list(c.get("integrations") or [])
    if subs:
        import os as _os

        from emb_apps.integrations import Integrations

        service.integrations = Integrations(str(c.get("robot_id", "robot")))
        for s in subs:
            secret = _os.environ.get(str(s.get("secret_env", "")), "").encode()
            if len(secret) < 16:
                _log.warning(
                    "集成订阅 %s 缺少签名密钥（环境变量 %s），跳过",
                    s.get("url"),
                    s.get("secret_env"),
                )
                continue
            service.integrations.subscribe(str(s["url"]), list(s.get("events", ["*"])), secret)
        service.integrations.start()
        service.event_listeners.append(service.integrations.on_event)

    # 产业级清单 1.9：停止类别（IEC 60204-1）
    if c.get("stop_categories", True):
        from emb_apps.stop_policy import make_stop_manager

        service.stops = make_stop_manager(service)
    # 产业级清单 1.10：预测性维护（舵机温度 / 负载趋势与变点）
    pm = c.get("maintenance", True)
    if pm:
        from emb_apps.predictive import FleetHealthMonitor

        opts = dict(pm) if isinstance(pm, Mapping) else {}
        service.maintenance = FleetHealthMonitor(period_s=float(opts.get("period_s", 600.0)))
        if opts.get("limits"):
            service.maintenance.limits = {str(k): float(v) for k, v in dict(opts["limits"]).items()}

    lang = str(c.get("language", "zh"))
    service.language = lang if lang in ("zh", "en") else "zh"
    if service.arm_guard is not None:
        service.arm_guard.lang = service.language
    va = getattr(service, "voice", None)
    if va is not None and not dict(c.get("voice") or {}).get("language"):
        va.lang = service.language


def build_voice(service: Any, vc: Mapping[str, Any]) -> Any:
    """语音：麦克风 → VAD → 本地 ASR → VoiceAssistant（唤醒词 / 安全词 / 追问）→ 服务；反馈走本地 TTS。

    麦克风源由部署方注入（`service.mic_source`：() -> int16 帧 | None）；没有时只建 TTS 播报（不收音）。
    """
    from emb_apps.voice import VoiceAssistant
    from emb_apps.voice_engines import AudioLoop, HttpAsr, HttpTts

    tts = HttpTts(str(vc.get("tts_url", "http://127.0.0.1:5000/")))

    def submit(text: str) -> Any:
        # 换层时用户说"到了"：确认到达，不当作新指令
        fn = getattr(getattr(service.agent, "generalist", None), "floor_nav", None)
        if fn is not None and text.strip().rstrip("了啦。！!") in ("到", "到了", "好了", "放好"):
            fn.confirm()
            return None
        return service.submit(text, owner="voice")

    va = VoiceAssistant(
        submit,
        service.answer,
        service.trigger_estop,
        tts,
        tuple(vc.get("wake_words") or ("小机", "机器人")),
        lang=str(vc.get("language") or getattr(service, "language", "zh")),
    )

    def on_event(ev: Mapping[str, Any]) -> None:
        k = ev.get("kind")
        if k == "question":
            va.on_question(str(ev.get("question", "")), list(ev.get("options") or []))
        elif (
            k == "task_finished"
            and ev.get("status") in ("succeeded", "failed")
            and not str(ev.get("instruction", "")).startswith("@answer:")
        ):
            va.on_result(ev.get("status") == "succeeded", "", ev.get("explanation"))

    service.event_listeners.append(on_event)
    service.voice = va
    src = getattr(service, "mic_source", None)
    if src is None:
        return None
    loop = AudioLoop(src, HttpAsr(str(vc.get("asr_url", "http://127.0.0.1:8178/inference"))), va)
    loop.start()
    return loop


# ---------------------------------------------------------------- 多楼层


def attach_floors(service: Any, cfg: Mapping[str, Any], config_root: Path) -> Any:
    """`product.floors`（见 `emb_mapping.floors.FloorSet.from_config`）：每层地图 + 换层方式。

    导航入口包一层：目标地点在其他楼层（或写成 "2F/卧室"）时交给 `FloorExecutor`；同层不变。
    """
    from emb_apps.floors_exec import FloorExecutor
    from emb_mapping.floors import FloorSet
    from emb_mapping.occupancy import OccupancyGrid

    fs = FloorSet.from_config(cfg)
    maps = {}
    for name, f in fs.floors.items():
        g = OccupancyGrid.from_pgm(config_root / f.map_yaml)
        for (
            x0,
            y0,
            x1,
            y1,
        ) in f.hazard_boxes:  # 楼梯口等危险区域（x0, y0, x1, y1）：标为占据，规划不会靠近
            from emb_mapping.occupancy import Box2D

            g.fill_box(Box2D((x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2))
        maps[name] = g
    fx = FloorExecutor(service, fs, maps)
    # 平台缺口 G7：楼宇电梯接口（product.floors.building: {url, robot_id, elevator, inside}；密钥 EMB_BUILDING_SECRET）
    bc = dict(cfg.get("building") or {})
    fx.gateway_configured = bool(
        bc.get("url")
    )  # 集成待办 P2-4：装配清单据此判断降级 / 未配置 / 已连接
    fx.gateway_connected = False
    fx.gateway_error = ""
    if bc.get("url"):
        try:
            from emb_apps.building import BuildingClient, ElevatorRide

            client = BuildingClient(str(bc["url"]), str(bc.get("robot_id", "robot")))
            fx.elevator = ElevatorRide(client, lambda p: False, lambda f: False)
            fx.elevator_cfg = {
                "elevator": str(bc.get("elevator", "1")),
                "inside": str(bc.get("inside", "elevator_inside")),
            }
            fx.gateway_connected = (
                True  # 客户端构造成功（尚未真正呼梯验证连通性，仅参数 / 密钥齐备）
            )
        except (ValueError, ImportError) as exc:
            fx.gateway_error = str(exc)
            _log.warning("楼宇电梯接口未启用：%s", exc)
    service.floors, service.floor_exec = fs, fx
    agent = service.agent
    same_floor_navigate = agent.navigate

    def navigate(target: str) -> Any:
        floor = None
        if "/" in target:
            floor, target = target.split("/", 1)
        try:
            dst = fs.locate_place(target, floor)
        except Exception:
            return same_floor_navigate(target)
        if dst == fs.current:
            return same_floor_navigate(target)
        agent.manip.stow()
        return fx.go(target, dst)

    agent.navigate = navigate
    return fx


# ---------------------------------------------------------------- 地图


def static_grid(service: Any) -> Any:
    planner = getattr(getattr(service.agent, "navigator", None), "planner", None)
    return getattr(planner, "_static", None) or getattr(planner, "grid", None)


def swap_static_map(service: Any, grid: Any) -> Path | None:
    """确认后的地图变化生效：规划器静态层、定位器似然场都换成新地图；有地图文件时按版本保存。"""
    from emb_mapping.map_update import save_versioned
    from emb_mapping.planning import GridPlanner

    a = service.agent
    planner = a.navigator.planner
    if hasattr(planner, "_static"):
        planner._static = grid.copy()
    GridPlanner.__init__(planner, grid, planner.config)
    loc = a.localizer
    inner = getattr(loc, "inner", loc)
    if inner is not None and hasattr(inner, "field"):
        from emb_mapping.scan_localizer import LikelihoodField

        inner.field = LikelihoodField(grid, inner.config.sigma_m)
    path = getattr(service, "map_yaml", None)
    if path:
        return save_versioned(grid, path)
    d = getattr(service, "product_data_dir", None)
    return save_versioned(grid, Path(d) / "maps" / "current.yaml") if d else None


def export_diagnostics(service: Any) -> Path:
    from emb_apps.diagnostics import export

    d = Path(getattr(service, "product_data_dir", "outputs"))
    # 生效配置（装配时的完整实验 / 导航配置 + 选项）写进诊断包，敏感字段由 export 脱敏
    return Path(
        export(
            service,
            d / "diagnostics",
            d,
            getattr(service, "product_version", ""),
            config=getattr(service, "effective_config", None),
        )
    )
