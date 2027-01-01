"""安全配置加载（JSON，Python 与 C++ 共用，见 ADR-0008）。

格式::

    {
      "schema_version": 1,
      "joint_limits":    {"lower_rad": [...], "upper_rad": [...], "margin_rad": 0.05},
      "velocity_limits": {"max_rad_s": [...]},
      "workspace":       {"chain": "sim_arm3" | {内联链}, "min_xyz_m": [...], "max_xyz_m": [...]},
      "effort_limits":   {"max_abs_nm": [...], "require_effort": false},
      "speed_scale":     1.0              # 可选，(0, 1]，作用于 velocity_limits（首次运行新策略取 0.5）
    }

- 各节可省略；过滤器顺序固定为 joint_limits → velocity_limits → workspace → effort_limits。
- 任何数值为 null 视为未标定，直接报错（防止未标定就上真机）。
- `workspace.chain` 为字符串时从 `<config_root>/robot/chains/<name>.yaml` 读取；
  C++ 运行时只接受内联链，用 `resolve_config()` 生成内联版本。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from emb_core.errors import ConfigError
from emb_core.interfaces import SafetyFilter
from emb_core.kinematics import KinematicChain
from emb_safety.chain import SafetyChain
from emb_safety.filters import EffortGuard, JointLimitFilter, VelocityLimitFilter, WorkspaceFilter

SCHEMA_VERSION = 1
SECTIONS = ("joint_limits", "velocity_limits", "workspace", "effort_limits", "collision")
# collision（产品待办 P1）：{"effort_jump_nm": [...], "track_err_rad": 0.25, "track_jump_rad": 0.05,
#   "ignore_joints": [5]} —— 只在 Python 主链路使用；C++ 运行时 resolve_config 时去掉该节（有状态，不进黄金用例）


def _reject_nulls(value: Any, path: str) -> None:
    if value is None:
        raise ConfigError(f"安全配置 {path} 为 null：真机尚未标定，请先完成标定再填写")
    if isinstance(value, Mapping):
        for k, v in value.items():
            _reject_nulls(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _reject_nulls(v, f"{path}[{i}]")


def load_safety_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"安全配置文件不存在：{p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"安全配置不是合法 JSON {p}：{exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"安全配置顶层必须是对象：{p}")
    return data


def _chain_from(spec: Any, config_root: Path | None) -> KinematicChain:
    if isinstance(spec, Mapping):
        return KinematicChain.from_dict(spec)
    if isinstance(spec, str):
        if config_root is None:
            raise ConfigError("workspace.chain 是名称，需要提供 config_root")
        return KinematicChain.from_yaml(config_root / "robot" / "chains" / f"{spec}.yaml")
    raise ConfigError(f"workspace.chain 应为名称或对象：{spec!r}")


def validate(cfg: Mapping[str, Any]) -> None:
    version = cfg.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ConfigError(f"安全配置 schema_version 应为 {SCHEMA_VERSION}，实际 {version!r}")
    unknown = set(cfg) - {"schema_version", "description", "speed_scale", *SECTIONS}
    if unknown:
        raise ConfigError(f"安全配置含未知字段：{sorted(unknown)}")
    for section in SECTIONS:
        if section in cfg:
            _reject_nulls(cfg[section], section)
    scale = cfg.get("speed_scale", 1.0)
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not 0 < float(scale) <= 1:
        raise ConfigError(f"speed_scale 应在 (0, 1]：{scale!r}")


def build_filters(
    cfg: Mapping[str, Any], control_period_s: float, config_root: Path | None = None
) -> list[SafetyFilter]:
    validate(cfg)
    filters: list[SafetyFilter] = []
    try:
        if "joint_limits" in cfg:
            s = cfg["joint_limits"]
            filters.append(
                JointLimitFilter(s["lower_rad"], s["upper_rad"], float(s.get("margin_rad", 0.0)))
            )
        if "velocity_limits" in cfg:
            scale = float(cfg.get("speed_scale", 1.0))
            vmax = [float(v) * scale for v in cfg["velocity_limits"]["max_rad_s"]]
            filters.append(VelocityLimitFilter(vmax, control_period_s))
        if "workspace" in cfg:
            s = cfg["workspace"]
            filters.append(
                WorkspaceFilter(
                    _chain_from(s["chain"], config_root), s["min_xyz_m"], s["max_xyz_m"]
                )
            )
        if "effort_limits" in cfg:
            s = cfg["effort_limits"]
            filters.append(EffortGuard(s["max_abs_nm"], bool(s.get("require_effort", False))))
        if "collision" in cfg:
            from emb_safety.collision_detect import CollisionDetector

            s = cfg["collision"]
            filters.append(
                CollisionDetector(
                    s["effort_jump_nm"],
                    control_period_s,
                    float(s.get("track_err_rad", 0.25)),
                    float(s.get("track_jump_rad", 0.05)),
                    float(s.get("baseline_tau_s", 0.5)),
                    [int(i) for i in s.get("ignore_joints", ())],
                )
            )
    except KeyError as exc:
        raise ConfigError(f"安全配置缺少字段：{exc}") from exc
    return filters


def build_chain(
    cfg: Mapping[str, Any], control_period_s: float, config_root: Path | None = None
) -> SafetyChain:
    """由配置字典构造安全链。"""
    return SafetyChain(build_filters(cfg, control_period_s, config_root))


def load_chain(
    path: str | Path, control_period_s: float, config_root: Path | None = None
) -> SafetyChain:
    """由 JSON 文件构造安全链。`config_root` 默认取文件所在目录的上一级（configs/）。"""
    p = Path(path)
    root = config_root if config_root is not None else p.resolve().parent.parent
    return build_chain(load_safety_json(p), control_period_s, root)


def resolve_config(cfg: Mapping[str, Any], config_root: Path | None) -> dict[str, Any]:
    """把 workspace.chain 的名称替换为内联链，供 C++ 运行时使用。"""
    out: dict[str, Any] = json.loads(json.dumps(dict(cfg)))
    ws = out.get("workspace")
    if isinstance(ws, dict) and isinstance(ws.get("chain"), str):
        if config_root is None:
            raise ConfigError("需要 config_root 才能内联 workspace.chain")
        path = config_root / "robot" / "chains" / f"{ws['chain']}.yaml"
        if not path.is_file():
            raise ConfigError(f"运动学链文件不存在：{path}")
        ws["chain"] = yaml.safe_load(path.read_text(encoding="utf-8"))
    out.pop("collision", None)  # C++ 运行时不支持（有状态检测只在 Python 主链路）
    return out
