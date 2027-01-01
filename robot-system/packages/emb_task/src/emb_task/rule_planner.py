"""基于规则模板的规划器（确定性基线与兜底，ADR-0013）。

配置示例（configs/task/planner_rules.yaml）::

    rules:
      - pattern: "把(?P<object>\\S+?)放(到|进)(?P<location>\\S+)"
        steps:
          - {skill: pick, args: {object: "{object}"}}
          - {skill: place, args: {location: "{location}"}}
    aliases:
      杯子: cup
      水槽: sink

模板中的 `{组名}` 用正则命名组替换，替换前先查别名表（中文物体名 → 目录中的英文 id）。
规则按顺序匹配，第一条匹配的生效。

可选的派生组 `derived`：`{<组名>_<后缀>: {值: 派生值}}`，例如放置位置 → 需要导航到的地点::

    derived:
      location_place: {bowl: counter, counter: counter, table: table}

模板中写 `{location_place}` 即可（按 `location` 组的值查表；查不到时报规划错误）。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from emb_core.errors import ConfigError, PlanningError
from emb_core.interfaces import Plan, PlanStep


@dataclass(frozen=True)
class Rule:
    pattern: re.Pattern[str]
    steps: tuple[Mapping[str, Any], ...]


def _fill(value: Any, groups: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        # 整个值就是一个占位符时直接替换（避免 format 对大括号的歧义）
        full = re.fullmatch(r"\{(\w+)\}", value)
        if full:
            key = full.group(1)
            if key not in groups:
                raise PlanningError(f"模板引用了不存在的组 {key}")
            return groups[key]
        return re.sub(r"\{(\w+)\}", lambda m: groups.get(m.group(1), m.group(0)), value)
    if isinstance(value, Mapping):
        return {k: _fill(v, groups) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, groups) for v in value]
    return value


class RuleBasedPlanner:
    """正则模板规划器。"""

    def __init__(
        self,
        rules: Sequence[Mapping[str, Any]],
        aliases: Mapping[str, str] | None = None,
        derived: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        if not rules:
            raise ConfigError("规则规划器至少需要一条规则")
        compiled = []
        for i, r in enumerate(rules):
            try:
                pattern = re.compile(str(r["pattern"]))
                steps = tuple(dict(s) for s in r["steps"])
            except (KeyError, TypeError, re.error) as exc:
                raise ConfigError(f"第 {i + 1} 条规则格式错误：{exc}") from exc
            compiled.append(Rule(pattern, steps))
        self._rules = tuple(compiled)
        self._aliases = dict(aliases or {})
        self._derived = {str(k): dict(v) for k, v in (derived or {}).items()}

    def plan(self, instruction: str, context: Mapping[str, Any]) -> Plan:
        text = instruction.strip()
        for rule in self._rules:
            m = rule.pattern.search(text)
            if not m:
                continue
            groups = {k: self._aliases.get(v, v) for k, v in m.groupdict().items() if v is not None}
            for key, table in self._derived.items():
                src = next((g for g in groups if key.startswith(g + "_")), None)
                if src is not None:
                    if groups[src] not in table:
                        raise PlanningError(f"派生组 {key}：{src}={groups[src]!r} 没有对应值")
                    groups[key] = table[groups[src]]
            steps = tuple(
                PlanStep(skill=str(s["skill"]), args=_fill(dict(s.get("args", {})), groups))
                for s in rule.steps
            )
            return Plan(instruction=instruction, steps=steps)
        raise PlanningError(f"没有规则能解析指令：{instruction!r}")
