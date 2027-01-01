#!/usr/bin/env python3
"""任务层演示：自然语言 → 规则规划 → 计划校验 → 执行（技能用打印替身）。

也演示校验如何拦截不合法的计划（大模型常见错误：没抓就放、调用不存在的技能）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import _path
import yaml

from emb_core.errors import PlanningError
from emb_core.interfaces import Plan, PlanStep, SkillResult, SkillStatus
from emb_task import RuleBasedPlanner, SkillCatalog, TaskExecutor, validate_plan


class PrintSkill:
    def __init__(self, name: str) -> None:
        self.name = name

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        print(f"    执行 {self.name}({dict(args)})")
        return SkillResult(SkillStatus.SUCCEEDED, "ok")


def main() -> int:
    catalog = SkillCatalog.load(_path.CONFIGS / "task" / "skills.yaml")
    rules = yaml.safe_load(
        (_path.CONFIGS / "task" / "planner_rules.yaml").read_text(encoding="utf-8")
    )
    planner = RuleBasedPlanner(rules["rules"], rules["aliases"])
    skills = {n: PrintSkill(n) for n in catalog.names}
    ex = TaskExecutor(skills, catalog, planner)  # type: ignore[arg-type]
    for text in ("把杯子放到水槽", "拿起红色方块", "put the cube in the bowl", "唱首歌"):
        print(f"指令：{text}")
        r = ex.run(text)
        print(f"  → {'完成' if r.success else '失败'}：{r.reason}\n")

    print("计划校验拦截的例子：")
    for desc, plan in (
        ("没抓就放", Plan("x", (PlanStep("place", {"location": "sink"}),))),
        ("不存在的技能", Plan("x", (PlanStep("fly", {}),))),
        (
            "地点不在枚举中",
            Plan(
                "x", (PlanStep("pick", {"object": "cup"}), PlanStep("place", {"location": "moon"}))
            ),
        ),
    ):
        try:
            validate_plan(plan, catalog)
        except PlanningError as e:
            print(f"  {desc}：{e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
