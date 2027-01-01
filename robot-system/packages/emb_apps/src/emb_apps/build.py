"""按实验配置组装运行时对象（L5 只做组装，不含业务逻辑）。

实验配置的约定键（configs/experiment/*.yaml 组合后）::

    name: <实验名>
    seed: 0
    sim: true                 # 仿真使用 SimClock；真机为 false
    robot:  {type: assembly, arms: {...}, cameras: {...}, safety: {<臂>: <安全配置名>}}
    policy: {type: ...}
    task:   {type: ..., protocol: {...}}     # 评测时需要
    loop:   {control_hz, policy_period_s, timeout_s, ...}
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from emb_core.clock import Clock, MonotonicClock, SimClock
from emb_core.config import dump_yaml
from emb_core.errors import ConfigError
from emb_core.interfaces import Policy, Robot
from emb_core.registry import BuildContext, Registry
from emb_eval.protocol import EvalProtocol
from emb_eval.tasks import TaskEnv
from emb_safety.base_filter import BaseSafetyFilter, SafeBase
from emb_safety.chain import SafetyChain
from emb_safety.config import load_chain
from emb_safety.estop import SoftwareEStop
from emb_skills.loop import LoopConfig


@dataclass
class Session:
    """一次运行需要的全部对象。"""

    name: str
    cfg: dict[str, Any]
    registry: Registry
    clock: Clock
    ctx: BuildContext
    robot: Robot
    safety: dict[str, SafetyChain]
    loop: LoopConfig
    base_safety: BaseSafetyFilter | None = None
    policy: Policy | None = None
    task: TaskEnv | None = None
    protocol: EvalProtocol | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def is_sim(self) -> bool:
        return bool(self.cfg.get("sim", False))

    def make_estop(self) -> SoftwareEStop:
        """软件急停：锁存本会话所有机械臂安全链和底盘安全过滤。"""
        bases = [self.base_safety] if self.base_safety is not None else []
        return SoftwareEStop(self.safety.values(), bases)

    def close(self) -> None:
        """释放策略和设备。可重复调用；尽量全部释放，最后抛出第一个错误。"""
        errors: list[Exception] = []
        for fn in reversed(self.extras.pop("closers", [])):
            try:
                fn()
            except Exception as exc:  # 尽量全部释放
                errors.append(exc)
        for obj in (self.policy, self.task):
            close = getattr(obj, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # 清理路径上尽量继续
                    errors.append(exc)
        try:
            self.robot.disconnect()
        except Exception as exc:
            errors.append(exc)
        if errors:
            raise errors[0]

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def build_safety(
    robot_cfg: Mapping[str, Any],
    robot: Robot,
    control_hz: float,
    config_root: Path,
    allow_pass_through: bool,
) -> dict[str, SafetyChain]:
    """每个机械臂一条安全链。缺少配置直接报错（所有指令必须经过安全链）。"""
    mapping = robot_cfg.get("safety") or {}
    if not isinstance(mapping, Mapping):
        raise ConfigError("robot.safety 应为 {臂名: 安全配置名}")
    chains: dict[str, SafetyChain] = {}
    for arm in robot.arms:
        name = mapping.get(arm)
        if name is None:
            raise ConfigError(f"机械臂 {arm} 没有配置安全链（robot.safety.{arm}）")
        if name == "pass_through":
            if not allow_pass_through:
                raise ConfigError("pass_through 安全链只允许在仿真中使用")
            chains[arm] = SafetyChain([], name="pass_through")
            continue
        chains[arm] = load_chain(
            config_root / "safety" / f"{name}.json", 1.0 / control_hz, config_root
        )
    return chains


def wrap_base_safety(
    robot: Any, robot_cfg: Mapping[str, Any], config_root: Path
) -> BaseSafetyFilter | None:
    """底盘必须经过安全过滤（方案 6.4.5）：把 `robot.base` 替换为 `SafeBase`。

    配置 `robot.base_safety`：安全配置名（`configs/safety/<名>.json`）或内联字典；未配置时用 `base_default`。
    """
    if getattr(robot, "base", None) is None:
        return None
    spec = robot_cfg.get("base_safety", "base_default")
    if isinstance(spec, str):
        path = config_root / "safety" / f"{spec}.json"
        if not path.is_file():
            raise ConfigError(f"底盘安全配置不存在：{path}")
        spec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(spec, Mapping):
        raise ConfigError("robot.base_safety 应为配置名或字典")
    base_filter = BaseSafetyFilter.from_dict(spec)
    replace = getattr(robot, "replace_base", None)
    if not callable(replace):
        raise ConfigError("机器人实现不支持替换底盘（需要 replace_base），无法接入底盘安全过滤")
    battery = getattr(robot, "battery", None)
    reader = battery.voltage if battery is not None else None
    replace(SafeBase(robot.base, base_filter, battery_reader=reader))
    return base_filter


def build_session(
    cfg: dict[str, Any],
    config_root: Path,
    with_policy: bool = True,
    with_task: bool = False,
    registry: Registry | None = None,
) -> Session:
    reg = registry or Registry.default()
    sim = bool(cfg.get("sim", False))
    clock: Clock = SimClock() if sim else MonotonicClock()
    ctx = BuildContext(registry=reg, clock=clock, config_root=config_root)
    for key in ("robot", "loop"):
        if key not in cfg:
            raise ConfigError(f"实验配置缺少 {key}")
    loop = LoopConfig.from_dict(cfg["loop"])
    robot_cfg = dict(cfg["robot"])
    robot = reg.create("robot", robot_cfg, ctx)
    try:
        safety = build_safety(
            robot_cfg, robot, loop.control_hz, config_root, allow_pass_through=sim
        )
        base_safety = wrap_base_safety(robot, robot_cfg, config_root)
        ctx.extras["action_names"] = robot.action_names
        session = Session(
            name=str(cfg.get("name", "unnamed")),
            cfg=cfg,
            registry=reg,
            clock=clock,
            ctx=ctx,
            robot=robot,
            safety=safety,
            loop=loop,
            base_safety=base_safety,
        )
        scene = _find_scene(robot)
        if scene is not None:
            # 仿真特权信息（物体真值）只通过 extras 交给任务和专家，不进入策略观测（ADR-0016）
            ctx.extras["scene"] = scene
            session.extras["scene"] = scene
        if with_policy:
            if "policy" not in cfg:
                raise ConfigError("实验配置缺少 policy")
            session.policy = reg.create("policy", cfg["policy"], ctx)
        if with_task:
            task_cfg = dict(cfg.get("task") or {})
            if not task_cfg:
                raise ConfigError("评测需要 task 配置")
            protocol_cfg = task_cfg.pop("protocol", None)
            if not isinstance(protocol_cfg, Mapping):
                raise ConfigError("task 配置需要 protocol 段（评测协议）")
            protocol = EvalProtocol.from_dict(protocol_cfg)
            if "seed" in cfg and "seed" not in protocol_cfg:
                protocol = EvalProtocol(
                    protocol.conditions,
                    protocol.trials_per_condition,
                    int(cfg["seed"]),
                    protocol.shuffle,
                )
            session.task = reg.create("task", task_cfg, ctx)
            session.protocol = protocol
    except BaseException:
        # 组装失败：释放已创建的对象（真机上避免占住串口）
        _safe_disconnect(robot)
        raise
    return session


def _find_scene(robot: Robot) -> Any:
    """设备中如果有仿真场景句柄（`scene` 属性），返回第一个；真机返回 None。"""
    for dev in [*robot.arms.values(), *robot.cameras.values(), robot.base]:
        scene = getattr(dev, "scene", None)
        if scene is not None:
            return scene
    return None


def _safe_disconnect(robot: Robot) -> None:
    try:
        robot.disconnect()
    except Exception:  # 已在异常路径上，不掩盖原始异常
        pass


def git_commit(repo: Path) -> str:
    """当前 commit（带 -dirty 标记）；不是 git 仓库时返回 "unknown"。"""
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def config_hash(cfg: Mapping[str, Any]) -> str:
    text = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def write_run_config(out_dir: Path, cfg: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(dump_yaml(cfg), encoding="utf-8")
