"""配置组合（语法兼容 Hydra defaults 的子集，见 ADR-0006）。

    cfg = load_experiment("sim_reach_scripted", config_root=Path("configs"),
                          overrides=["protocol.trials_per_condition=50"])

实验文件::

    defaults:
      - robot: sim_arm3        # 加载 configs/robot/sim_arm3.yaml 到 cfg["robot"]
      - policy: scripted_reach
    name: sim_reach_scripted   # 本体最后合并

插值：`${env:VAR}`、`${env:VAR,默认值}`、`${a.b.c}`。
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from emb_core.errors import ConfigError

_INTERP = re.compile(r"\$\{([^}]+)\}")
_MISSING = object()


def find_config_root(start: Path | None = None) -> Path:
    """从 `start`（默认当前目录）向上查找含 configs/ 的目录；也可用环境变量 EMB_CONFIG_ROOT 指定。"""
    env = os.environ.get("EMB_CONFIG_ROOT")
    if env:
        p = Path(env).expanduser()
        if not p.is_dir():
            raise ConfigError(f"EMB_CONFIG_ROOT 指向的目录不存在：{p}")
        return p
    cur = (start or Path.cwd()).resolve()
    for d in (cur, *cur.parents):
        if (d / "configs").is_dir() and (d / "configs" / "experiment").is_dir():
            return d / "configs"
    raise ConfigError("找不到 configs/ 目录；请在仓库内运行或设置 EMB_CONFIG_ROOT")


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"配置文件不存在：{path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"配置文件解析失败 {path}：{exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置文件顶层必须是字典：{path}")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """深度合并：字典递归合并，其他类型（含列表）整体替换。不修改输入。"""
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_nav(config_root: Path, name: str, _seen: tuple[str, ...] = ()) -> dict[str, Any]:
    """加载 `configs/nav/<name>.yaml`；支持 `extends: <另一个 nav 名>`（先加载父配置再深度合并本文件）。

    用于分档真机配置（bringup → nav → full 只写与上一档不同的部分）和参考配置。
    没有 `extends` 的文件与 `load_yaml` 结果完全相同（旧行为不变）。
    """
    if name in _seen:
        raise ConfigError(f"导航配置 extends 成环：{' → '.join((*_seen, name))}")
    data = load_yaml(Path(config_root) / "nav" / f"{name}.yaml")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    if not isinstance(parent, str) or not parent:
        raise ConfigError(f"nav/{name}.yaml: extends 应为导航配置名")
    return deep_merge(load_nav(config_root, parent, (*_seen, name)), data)


def nav_chain(config_root: Path, name: str) -> list[tuple[str, dict[str, Any]]]:
    """`extends` 继承链（迭代 v38）：[(配置名, 该文件原始内容去掉 extends)]，从最顶层父到 `name` 本身。"""
    chain: list[tuple[str, dict[str, Any]]] = []
    seen: list[str] = []
    cur: str | None = name
    while cur is not None:
        if cur in seen:
            raise ConfigError(f"导航配置 extends 成环：{' → '.join((*seen, cur))}")
        seen.append(cur)
        data = load_yaml(Path(config_root) / "nav" / f"{cur}.yaml")
        parent = data.pop("extends", None)
        chain.append((cur, data))
        cur = str(parent) if parent else None
    return list(reversed(chain))


def load_nav_with_provenance(config_root: Path, name: str) -> tuple[dict[str, Any], dict[str, str]]:
    """展开 `extends` 并记录每个叶子配置项最终来自哪个文件（迭代 v38）。结果与 `load_nav` 相同。"""
    merged: dict[str, Any] = {}
    origin: dict[str, str] = {}
    for fname, data in nav_chain(config_root, name):
        merged = deep_merge(merged, data)
        for k in flatten(data):
            origin[k] = fname
            # 本文件把某个父级键整体替换成标量 / 列表时，父级更深的子键不再存在
            for sub in [s for s in origin if s.startswith(k + ".")]:
                del origin[sub]
    return merged, {k: origin.get(k, "?") for k in flatten(merged)}


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """嵌套字典 → 点分路径（迭代 v11）。列表整体作为叶子值（与 deep_merge 的"列表整体替换"一致）。"""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping) and v:
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def diff_configs(
    a: Mapping[str, Any], b: Mapping[str, Any]
) -> dict[str, list[tuple[str, Any, Any]]]:
    """两份配置的差异：{"added": [(路径, None, 新值)], "removed": [(路径, 旧值, None)], "changed": [(路径, 旧, 新)]}。"""
    fa, fb = flatten(a), flatten(b)
    return {
        "added": [(k, None, fb[k]) for k in sorted(set(fb) - set(fa))],
        "removed": [(k, fa[k], None) for k in sorted(set(fa) - set(fb))],
        "changed": [(k, fa[k], fb[k]) for k in sorted(set(fa) & set(fb)) if fa[k] != fb[k]],
    }


def set_by_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    """按点分路径设置值，缺失的中间层自动创建。"""
    parts = dotted.split(".")
    node: dict[str, Any] = cfg
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


def get_by_path(cfg: Mapping[str, Any], dotted: str, default: Any = _MISSING) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            if default is _MISSING:
                raise ConfigError(f"配置中没有 {dotted}")
            return default
    return node


def apply_overrides(cfg: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """应用命令行覆盖 `a.b.c=值`，值按 YAML 解析。"""
    result = copy.deepcopy(cfg)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"覆盖项格式应为 key=value：{item!r}")
        try:
            value = yaml.safe_load(raw) if raw != "" else ""
        except yaml.YAMLError as exc:
            raise ConfigError(f"覆盖项的值无法解析 {item!r}：{exc}") from exc
        set_by_path(result, key.strip(), value)
    return result


def resolve_interpolations(cfg: dict[str, Any]) -> dict[str, Any]:
    """解析 ${env:VAR[,默认]} 与 ${a.b.c}。检测循环引用。"""
    root = copy.deepcopy(cfg)

    def resolve_ref(expr: str, stack: tuple[str, ...]) -> Any:
        expr = expr.strip()
        if expr.startswith("env:"):
            name, has_default, default = expr[4:].partition(",")
            value = os.environ.get(name.strip())
            if value is None:
                if not has_default:
                    raise ConfigError(f"环境变量 {name.strip()} 未设置")
                return os.path.expanduser(default.strip())
            return os.path.expanduser(value)
        if expr in stack:
            raise ConfigError(f"配置插值存在循环引用：{' -> '.join((*stack, expr))}")
        return resolve_value(get_by_path(root, expr), (*stack, expr))

    def resolve_value(value: Any, stack: tuple[str, ...]) -> Any:
        if isinstance(value, dict):
            return {k: resolve_value(v, stack) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve_value(v, stack) for v in value]
        if isinstance(value, str):
            full = _INTERP.fullmatch(value)
            if full:
                return resolve_ref(full.group(1), stack)
            return _INTERP.sub(lambda m: str(resolve_ref(m.group(1), stack)), value)
        return value

    resolved = resolve_value(root, ())
    if not isinstance(resolved, dict):
        raise ConfigError("配置解析结果不是字典")
    return resolved


def compose(cfg: Mapping[str, Any], config_root: Path) -> dict[str, Any]:
    """展开 defaults 列表。"""
    defaults = cfg.get("defaults", [])
    if not isinstance(defaults, list):
        raise ConfigError("defaults 必须是列表")
    result: dict[str, Any] = {}
    for item in defaults:
        if not isinstance(item, Mapping) or len(item) != 1:
            raise ConfigError(f"defaults 中每项应为 {{组: 名}}：{item!r}")
        ((group, name),) = item.items()
        if name is None:
            continue
        sub = load_yaml(config_root / str(group) / f"{name}.yaml")
        sub = compose(sub, config_root) if "defaults" in sub else sub
        result = deep_merge(result, {str(group): sub})
    body = {k: v for k, v in cfg.items() if k != "defaults"}
    return deep_merge(result, body)


def load_experiment(
    name_or_path: str | Path,
    config_root: Path | None = None,
    overrides: Iterable[str] = (),
) -> dict[str, Any]:
    """加载实验配置：展开 defaults → 应用覆盖 → 解析插值。"""
    root = config_root or find_config_root()
    candidate = Path(name_or_path)
    path = (
        candidate
        if candidate.suffix in {".yaml", ".yml"}
        else root / "experiment" / f"{name_or_path}.yaml"
    )
    cfg = compose(load_yaml(path), root)
    cfg = apply_overrides(cfg, overrides)
    return resolve_interpolations(cfg)


def dump_yaml(cfg: Mapping[str, Any]) -> str:
    """序列化为 YAML（保持键顺序，便于人读）。"""
    return yaml.safe_dump(dict(cfg), allow_unicode=True, sort_keys=False)
