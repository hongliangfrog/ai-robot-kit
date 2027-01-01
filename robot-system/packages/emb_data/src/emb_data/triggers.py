"""端侧数据触发器（数据闭环 D1）：哪些时刻值得采集。

规则（YAML，`configs/data/triggers.yaml`）：

    - name: grasp_failed
      when: {kind: task_finished, status: failed, "explanation.code": [E-MAN-001, E-MAN-002]}
      priority: 3          # 1 ~ 5，越大越先上传
      window_s: [-20, 5]   # 相对事件时刻的采集窗口
      cooldown_s: 300
      daily_quota: 20
    - name: low_confidence_localization
      when: {kind: health, "localization_confidence": {lt: 0.3}}

条件语法：键为事件字段（点号访问嵌套字段）；值为常量（相等）/ 列表（属于）/ 对象（`lt` `le` `gt` `ge` `ne` `in`
`contains` `regex`）。所有条件与（AND）；规则之间或（OR），命中的每条规则分别计冷却和配额。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_MISSING = object()


def get_path(ev: Mapping[str, Any], path: str) -> Any:
    cur: Any = ev
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return _MISSING
    return cur


OPS: dict[str, Callable[[Any, Any], bool]] = {
    "lt": lambda v, a: v < a,
    "le": lambda v, a: v <= a,
    "gt": lambda v, a: v > a,
    "ge": lambda v, a: v >= a,
    "ne": lambda v, a: v != a,
    "in": lambda v, a: v in a,
    "contains": lambda v, a: str(a) in str(v),
    "regex": lambda v, a: re.search(str(a), str(v)) is not None,
}


def _match(value: Any, cond: Any) -> bool:
    if value is _MISSING:
        return False
    if isinstance(cond, Mapping):
        for op, arg in cond.items():
            fn = OPS.get(op)
            if fn is None:
                raise ValueError(f"未知条件运算 {op!r}")
            try:
                if not fn(value, arg):
                    return False
            except TypeError:
                return False
        return True
    if isinstance(cond, list):
        return value in cond
    return bool(value == cond)


@dataclass(frozen=True)
class Rule:
    name: str
    when: Mapping[str, Any]
    priority: int = 1
    window_s: tuple[float, float] = (-10.0, 5.0)
    cooldown_s: float = 60.0
    daily_quota: int = 50
    streams: tuple[str, ...] = ()  # 空 = 全部流

    def matches(self, ev: Mapping[str, Any]) -> bool:
        return all(_match(get_path(ev, k), v) for k, v in self.when.items())


@dataclass
class Hit:
    rule: str
    priority: int
    t_event: float
    window_s: tuple[float, float]
    streams: tuple[str, ...]
    event: dict[str, Any]


@dataclass
class TriggerEngine:
    rules: list[Rule]
    clock: Callable[[], float] = time.time
    _last: dict[str, float] = field(default_factory=dict)
    _day: dict[str, tuple[str, int]] = field(default_factory=dict)
    suppressed: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def load(path: str | Path, clock: Callable[[], float] = time.time) -> TriggerEngine:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
        return TriggerEngine(rules_from_list(d), clock)

    def evaluate(self, ev: Mapping[str, Any]) -> list[Hit]:
        now = self.clock()
        day = time.strftime("%Y-%m-%d", time.localtime(now))
        hits = []
        for r in self.rules:
            if not r.matches(ev):
                continue
            if now - self._last.get(r.name, -1e18) < r.cooldown_s:
                self.suppressed[r.name] = self.suppressed.get(r.name, 0) + 1
                continue
            d, n = self._day.get(r.name, (day, 0))
            if d != day:
                n = 0
            if n >= r.daily_quota:
                self.suppressed[r.name] = self.suppressed.get(r.name, 0) + 1
                continue
            self._last[r.name] = now
            self._day[r.name] = (day, n + 1)
            t_ev = float(ev.get("t", now)) if isinstance(ev.get("t", now), (int, float)) else now
            hits.append(Hit(r.name, r.priority, t_ev, r.window_s, r.streams, dict(ev)))
        return sorted(hits, key=lambda h: -h.priority)


def rules_from_list(items: Sequence[Mapping[str, Any]]) -> list[Rule]:
    out = []
    names = set()
    for d in items:
        name = str(d["name"])
        if name in names:
            raise ValueError(f"触发规则重名：{name}")
        names.add(name)
        w = d.get("window_s", (-10.0, 5.0))
        r = Rule(
            name,
            dict(d.get("when") or {}),
            int(d.get("priority", 1)),
            (float(w[0]), float(w[1])),
            float(d.get("cooldown_s", 60.0)),
            int(d.get("daily_quota", 50)),
            tuple(d.get("streams", ())),
        )
        if not r.when:
            raise ValueError(f"触发规则 {name} 没有条件")
        if not 1 <= r.priority <= 5:
            raise ValueError(f"触发规则 {name} 的 priority 应在 1 ~ 5")
        if r.window_s[0] > 0 or r.window_s[1] < 0:
            raise ValueError(f"触发规则 {name} 的 window_s 应包含事件时刻（前负后正）")
        for v in r.when.values():
            if isinstance(v, Mapping):
                bad = set(v) - set(OPS)
                if bad:
                    raise ValueError(f"触发规则 {name} 含未知条件运算 {sorted(bad)}")
        out.append(r)
    return out
