"""场景回归集（差距 G8）：用 YAML 描述"世界长什么样、说什么话、期望什么结果"，每个真实失败都变成一个场景。

顶级团队的回归测试不是单元测试的堆砌，而是**场景库**（Waymo / Cruise 的 scenario-based testing 同一思路）：

    scenarios:
      - id: C3_red_ambiguous
        capability: 歧义 → 追问 → 回答
        instruction: 把红色的东西放到柜台上
        answer_contains: 中等            # 追问时选包含这个文字的选项
        expect: {kind: on, object: red_cup2, surface: counter}
        objects:                          # 可选：覆盖物体初始位置（仿真 body 名 → 水平位置）
          red_cup2: [2.56, 8.42]
        tags: [ambiguity, unregistered]

- `load(path)`：加载 + schema 校验（`emb_core.schema`）；
- `from_flight_record(record)`：从一条飞行记录生成场景草稿（指令、当时的物体布局），工程师补上期望；
- `Runner`：与仿真 / 智能体解耦——调用方提供 `reset(objects)`、`execute(instruction, answer)`、
  `judge(expect)` 三个回调，Runner 负责遍历、计时、汇总（按能力标签的通过率 + Wilson 区间）。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from emb_core.schema import require

EXPECT_KINDS = ("on", "in", "success", "reject", "ask")

SCENARIO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["scenarios"],
    "properties": {
        "scenarios": {
            "type": "array",
            "min_items": 1,
            "items": {
                "type": "object",
                "required": ["id", "instruction", "expect"],
                "additional": False,
                "properties": {
                    "id": {"type": "string", "min_length": 1},
                    "capability": {"type": "string"},
                    "instruction": {"type": "string", "min_length": 1},
                    "answer_contains": {"type": "string"},
                    "expect": {
                        "type": "object",
                        "required": ["kind"],
                        "properties": {
                            "kind": {"enum": list(EXPECT_KINDS)},
                            "object": {"type": "string"},
                            "surface": {"type": "string"},
                            "container": {"type": "string"},
                            "radius_m": {"type": "number", "minimum": 0.0},
                        },
                    },
                    "objects": {
                        "type": "object",
                        "values": {
                            "type": "array",
                            "items": {"type": "number"},
                            "min_items": 2,
                            "max_items": 3,
                        },
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "seed": {"type": "integer"},
                },
            },
        },
    },
}


@dataclass(frozen=True)
class Scenario:
    id: str
    instruction: str
    expect: Mapping[str, Any]
    capability: str = ""
    answer_contains: str = ""
    objects: Mapping[str, Sequence[float]] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    seed: int = 0


@dataclass
class ScenarioResult:
    id: str
    ok: bool
    detail: str
    asked: str = ""
    wall_s: float = 0.0
    capability: str = ""


def _fix_yaml11_bools(d: Any) -> Any:
    """YAML 1.1（PyYAML）把裸写的 on / off / yes / no 解析成布尔值：`expect: {kind: on}` 变成 kind = True。
    场景文件里 `on` 是合法的判定类型，这里把 expect.kind 的布尔值还原（True → "on"），其余字段不动。"""
    for s in (d or {}).get("scenarios", []) if isinstance(d, dict) else []:
        exp = s.get("expect") if isinstance(s, dict) else None
        if isinstance(exp, dict) and isinstance(exp.get("kind"), bool):
            exp["kind"] = "on" if exp["kind"] else "off"
    return d


def load(path: str | Path) -> list[Scenario]:
    d = _fix_yaml11_bools(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    require(d, SCENARIO_SCHEMA, f"场景文件 {path}")
    out = []
    ids = set()
    for s in d["scenarios"]:
        if s["id"] in ids:
            from emb_core.errors import ConfigError

            raise ConfigError(f"场景 id 重复：{s['id']}")
        ids.add(s["id"])
        out.append(
            Scenario(
                s["id"],
                s["instruction"],
                dict(s["expect"]),
                s.get("capability", ""),
                s.get("answer_contains", ""),
                dict(s.get("objects") or {}),
                tuple(s.get("tags") or ()),
                int(s.get("seed", 0)),
            )
        )
    return out


def from_flight_record(record: Any, scenario_id: str = "") -> dict[str, Any]:
    """飞行记录 → 场景草稿（字典，写成 YAML 后由工程师补 expect）。"""
    meta = getattr(record, "meta", {}) or {}
    rid = scenario_id or f"FR_{Path(str(getattr(record, 'path', 'x'))).name[:40]}"
    return {
        "id": rid,
        "capability": f"回归：{(meta.get('explanation') or {}).get('code', '')} {meta.get('reason', '')}".strip(),
        "instruction": str(meta.get("instruction", "")),
        "expect": {"kind": "success"},
        "tags": ["regression", "from_flight_record"],
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


class Runner:
    """与执行环境解耦的场景运行器。

    - `reset(scenario)`：复位世界（按 scenario.objects / seed）；
    - `execute(scenario)`：执行指令，返回 `(结果对象, 追问文本)`；结果对象需有 `success` / `reason`；
    - `judge(scenario, result)`：返回（是否通过, 说明）。`expect.kind` 为 reject / ask / success 时有默认判定。
    """

    def __init__(
        self,
        reset: Callable[[Scenario], None],
        execute: Callable[[Scenario], tuple[Any, str]],
        judge: Callable[[Scenario, Any], tuple[bool, str]] | None = None,
    ) -> None:
        self.reset, self.execute, self.judge = reset, execute, judge

    def _default_judge(self, s: Scenario, res: Any, asked: str) -> tuple[bool, str] | None:
        k = s.expect.get("kind")
        reason = str(getattr(res, "reason", ""))
        if k == "reject":
            return (
                not getattr(res, "success", False) and reason.startswith("planning_failed")
            ), reason
        if k == "ask":
            return bool(asked), asked or "没有追问"
        if k == "success":
            return bool(getattr(res, "success", False)), reason
        return None

    def run(self, scenarios: Iterable[Scenario], only: Sequence[str] = ()) -> list[ScenarioResult]:
        out = []
        for s in scenarios:
            if only and s.id not in only and not (set(only) & set(s.tags)):
                continue
            t0 = time.perf_counter()
            try:
                self.reset(s)
                res, asked = self.execute(s)
                verdict = self._default_judge(s, res, asked)
                if verdict is None:
                    if self.judge is None:
                        verdict = (False, f"没有 {s.expect.get('kind')} 类判定器")
                    else:
                        ok, why = self.judge(s, res)
                        verdict = (
                            ok and bool(getattr(res, "success", False)),
                            f"{getattr(res, 'reason', '')}；{why}",
                        )
            except Exception as exc:  # 场景异常不影响其他场景
                verdict, asked = (False, f"{type(exc).__name__}: {exc}"), ""
            out.append(
                ScenarioResult(
                    s.id,
                    bool(verdict[0]),
                    verdict[1],
                    asked,
                    round(time.perf_counter() - t0, 1),
                    s.capability,
                )
            )
        return out


def summarize(results: Sequence[ScenarioResult]) -> dict[str, Any]:
    by: dict[str, list[bool]] = {}
    for r in results:
        by.setdefault(r.capability or r.id, []).append(r.ok)
    k = sum(r.ok for r in results)
    lo, hi = wilson(k, len(results))
    return {
        "passed": k,
        "total": len(results),
        "wilson95": [round(lo, 3), round(hi, 3)],
        "by_capability": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(by.items())},
        "failed": [r.id for r in results if not r.ok],
    }
