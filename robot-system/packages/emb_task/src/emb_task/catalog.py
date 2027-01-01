"""技能目录与计划校验（ADR-0013）。

技能目录描述每个技能的参数和前置条件 / 效果，作用在一个很小的符号状态上::

    skills:
      pick:
        description: 抓取指定物体
        params:
          object: {type: str, required: true}
        preconditions: {holding: null}          # 手里必须是空的
        effects: {holding: "$object"}           # 之后手里拿着 object
      place:
        params:
          location: {type: str, required: true, enum: [table, sink, shelf]}
        preconditions: {holding: "$any"}        # 手里必须拿着东西
        effects: {holding: null}
      navigate_to:
        params: {target: {type: str, required: true}}
        effects: {at: "$target"}

值的写法：`null` 表示必须为空（或设为空）；`"$参数名"` 引用本步参数；`"$any"` 表示任意非空值。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from emb_core.errors import ConfigError, PlanningError
from emb_core.interfaces import Plan

_TYPES: dict[str, tuple[type, ...]] = {
    "str": (str,),
    "int": (int,),
    "float": (int, float),
    "bool": (bool,),
    "list": (list, tuple),
}
ANY = "$any"


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type: str = "str"
    required: bool = True
    enum: tuple[Any, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if self.type not in _TYPES:
            raise ConfigError(f"参数 {self.name} 的类型 {self.type!r} 不支持，可选 {list(_TYPES)}")

    def check(self, value: Any) -> str | None:
        """返回错误信息，合法时返回 None。"""
        expected = _TYPES[self.type]
        if self.type in ("int", "float") and isinstance(value, bool):
            return f"参数 {self.name} 应为 {self.type}，实际 bool"
        if not isinstance(value, expected):
            return f"参数 {self.name} 应为 {self.type}，实际 {type(value).__name__}"
        if self.enum and value not in self.enum:
            return f"参数 {self.name}={value!r} 不在允许值 {list(self.enum)} 中"
        return None


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str = ""
    params: tuple[ParamSpec, ...] = ()
    preconditions: Mapping[str, Any] = field(default_factory=dict)
    effects: Mapping[str, Any] = field(default_factory=dict)

    def param(self, name: str) -> ParamSpec | None:
        return next((p for p in self.params if p.name == name), None)


def _resolve(value: Any, args: Mapping[str, Any]) -> Any:
    if isinstance(value, str) and value.startswith("$") and value != ANY:
        key = value[1:]
        if key not in args:
            raise PlanningError(f"效果引用了未提供的参数 {key}")
        return args[key]
    return value


class SkillCatalog:
    """技能目录。"""

    def __init__(self, skills: Sequence[SkillSpec]) -> None:
        self._skills = {s.name: s for s in skills}
        if len(self._skills) != len(skills):
            raise ConfigError("技能目录中有重名技能")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._skills)

    def get(self, name: str) -> SkillSpec | None:
        return self._skills.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._skills

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> SkillCatalog:
        raw = d.get("skills")
        if not isinstance(raw, Mapping) or not raw:
            raise ConfigError("技能目录需要非空的 skills 字典")
        skills = []
        for name, raw_spec in raw.items():
            spec = raw_spec or {}
            params = tuple(
                ParamSpec(
                    name=str(pname),
                    type=str((p or {}).get("type", "str")),
                    required=bool((p or {}).get("required", True)),
                    enum=tuple((p or {}).get("enum", ())),
                    description=str((p or {}).get("description", "")),
                )
                for pname, p in dict(spec.get("params") or {}).items()
            )
            skills.append(
                SkillSpec(
                    name=str(name),
                    description=str(spec.get("description", "")),
                    params=params,
                    preconditions=dict(spec.get("preconditions") or {}),
                    effects=dict(spec.get("effects") or {}),
                )
            )
        return SkillCatalog(skills)

    @staticmethod
    def load(path: str | Path) -> SkillCatalog:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"技能目录文件不存在：{p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ConfigError(f"技能目录格式错误：{p}")
        return SkillCatalog.from_dict(data)

    def describe(self) -> str:
        """给大模型看的技能目录说明（紧凑的文本）。"""
        lines = []
        for s in self._skills.values():
            params = ", ".join(
                f"{p.name}: {p.type}{'' if p.required else '?'}"
                + (f" ∈ {list(p.enum)}" if p.enum else "")
                for p in s.params
            )
            lines.append(f"- {s.name}({params})：{s.description}")
        return "\n".join(lines)


def validate_step_args(spec: SkillSpec, args: Mapping[str, Any]) -> list[str]:
    errors = []
    for p in spec.params:
        if p.name not in args:
            if p.required:
                errors.append(f"缺少必填参数 {p.name}")
            continue
        err = p.check(args[p.name])
        if err:
            errors.append(err)
    unknown = set(args) - {p.name for p in spec.params}
    if unknown:
        errors.append(f"未知参数 {sorted(unknown)}")
    return errors


def check_preconditions(
    spec: SkillSpec, args: Mapping[str, Any], state: Mapping[str, Any]
) -> list[str]:
    errors = []
    for key, want in spec.preconditions.items():
        have = state.get(key)
        if want is None and have is not None:
            errors.append(f"前置条件 {key} 应为空，当前为 {have!r}")
        elif want == ANY and have is None:
            errors.append(f"前置条件 {key} 应非空")
        elif want is not None and want != ANY and have != _resolve(want, args):
            errors.append(f"前置条件 {key} 应为 {_resolve(want, args)!r}，当前为 {have!r}")
    return errors


def apply_effects(
    spec: SkillSpec, args: Mapping[str, Any], state: Mapping[str, Any]
) -> dict[str, Any]:
    new = dict(state)
    for key, value in spec.effects.items():
        new[key] = _resolve(value, args)
    return new


def validate_plan(
    plan: Plan, catalog: SkillCatalog, state: Mapping[str, Any] | None = None, max_steps: int = 50
) -> dict[str, Any]:
    """逐步模拟校验计划。成功返回最终符号状态；失败抛 `PlanningError`（含步骤序号和原因）。"""
    if not plan.steps:
        raise PlanningError("计划为空")
    if len(plan.steps) > max_steps:
        raise PlanningError(f"计划步数 {len(plan.steps)} 超过上限 {max_steps}")
    cur = dict(state or {})
    for i, step in enumerate(plan.steps, start=1):
        spec = catalog.get(step.skill)
        if spec is None:
            raise PlanningError(
                f"第 {i} 步：未知技能 {step.skill!r}，可用技能 {list(catalog.names)}"
            )
        errors = validate_step_args(spec, step.args)
        errors += check_preconditions(spec, step.args, cur)
        if errors:
            raise PlanningError(f"第 {i} 步 {step.skill}：" + "；".join(errors))
        cur = apply_effects(spec, step.args, cur)
    return cur
