"""执行前确认与计划预告（产品待办 P8 / P9）。

顶级产品不会闷头执行可能出事的指令：
- **危险物品**（刀、剪刀、药、热水、玻璃、电器……按类别）：执行前追问"要把刀拿过来吗？"；
- **不可逆 / 大范围**：`count = -1`（所有）、收拾整个台面、涉及 ≥ `many` 个物体 → 先说计划再做；
- **高价值目标**：放进垃圾桶、放到地上 → 确认；
- 其余直接执行，但给出一句**计划预告**（"我先去餐桌拿杯子，再去柜台"），用户能在开始前喊停。

纯函数：输入意图 + 编译好的计划 + 场景快照，输出 `Decision`（是否需要确认、问题、预告文本）。
规则来自配置（`configs/task/generalist.yaml` 的 `confirm` 段），代码里有保守默认值。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from emb_core.interfaces import Plan

DEFAULT_DANGEROUS = frozenset(
    {
        "knife",
        "scissors",
        "medicine",
        "pill",
        "glass",
        "kettle",
        "hot_water",
        "lighter",
        "battery",
        "cleaner",
        "bleach",
    }
)
DEFAULT_IRREVERSIBLE_TARGETS = frozenset({"trash", "bin", "floor", "垃圾桶", "地上", "地板"})

SKILL_ZH = {
    "navigate_to": "去{target}",
    "pick_object": "拿起{object_id}",
    "place_on": "放到{surface}",
    "look_at": "看看{surface}",
    "handover": "递给你",
    "put_back": "放回原处",
    "go_home": "回待命点",
    "pick_bimanual": "用两只手搬{object_id}",
    "open_part": "打开{part_id}",
    "press_button": "按{part_id}",
}


@dataclass(frozen=True)
class ConfirmConfig:
    dangerous: frozenset[str] = DEFAULT_DANGEROUS
    irreversible_targets: frozenset[str] = DEFAULT_IRREVERSIBLE_TARGETS
    many: int = 3
    announce: bool = True

    @staticmethod
    def from_dict(d: Mapping[str, Any] | None) -> ConfirmConfig:
        d = dict(d or {})
        return ConfirmConfig(
            frozenset(d.get("dangerous", DEFAULT_DANGEROUS)),
            frozenset(d.get("irreversible_targets", DEFAULT_IRREVERSIBLE_TARGETS)),
            int(d.get("many", 3)),
            bool(d.get("announce", True)),
        )


@dataclass
class Decision:
    need_confirm: bool = False
    question: str = ""
    reasons: list[str] = field(default_factory=list)
    announcement: str = ""


class _Safe(dict):  # type: ignore[type-arg]
    def __missing__(self, k: str) -> str:
        return ""


def describe_plan(plan: Plan, names: Mapping[str, str] | None = None, max_steps: int = 4) -> str:
    n = dict(names or {})
    parts = []
    for s in plan.steps:
        args = {k: n.get(str(v), str(v)) for k, v in s.args.items()}
        tmpl = SKILL_ZH.get(s.skill, s.skill)
        parts.append(tmpl.format_map(_Safe(args)))
    if not parts:
        return ""
    if len(parts) > max_steps:
        parts = parts[: max_steps - 1] + [f"…共 {len(plan.steps)} 步"]
    return "我先" + parts[0] + ("，然后" + "，再".join(parts[1:]) if len(parts) > 1 else "")


def decide(
    intent: Any,
    plan: Plan | None,
    objects: Sequence[Mapping[str, Any]],
    config: ConfirmConfig | None = None,
    names: Mapping[str, str] | None = None,
    confirmed: bool = False,
    category_zh: Mapping[str, str] | None = None,
) -> Decision:
    c = config or ConfirmConfig()
    d = Decision()
    if plan is None:
        return d
    by_id = {str(o["id"]): o for o in objects}
    picked = [
        str(s.args.get("object_id"))
        for s in plan.steps
        if s.skill in ("pick_object", "pick_bimanual")
    ]
    cats = {str(by_id.get(p, {}).get("category") or "") for p in picked}
    danger = sorted(cats & c.dangerous)
    if danger:
        d.reasons.append(f"dangerous:{','.join(danger)}")
    tgt = str(getattr(intent, "target", "") or "")
    if any(t and t in tgt for t in c.irreversible_targets):
        d.reasons.append("irreversible_target")
    if getattr(intent, "count", 1) == -1 or len(picked) >= c.many:
        d.reasons.append(f"many:{len(picked)}")
    if getattr(intent, "verb", "") == "tidy" and len(picked) >= c.many:
        d.reasons.append("tidy_many")
    d.announcement = describe_plan(plan, names) if c.announce else ""
    if d.reasons and not confirmed:
        d.need_confirm = True
        what = describe_plan(plan, names).removeprefix("我先")
        if danger:
            zh = dict(category_zh or {})
            d.question = f"这是{'、'.join(zh.get(x, x) for x in danger)}，确定要{what}吗？"
        elif "irreversible_target" in d.reasons:
            d.question = f"放到{tgt}之后可能找不回来，确定要{what}吗？"
        else:
            d.question = f"一共要搬 {len(picked)} 个东西（{what}），现在开始吗？"
    return d
