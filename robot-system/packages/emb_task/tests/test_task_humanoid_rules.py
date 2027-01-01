"""轮式人形机器人的技能目录与规则（configs/task/humanoid_*.yaml）：派生组、计划校验、执行器。"""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from emb_core.errors import PlanningError
from emb_core.interfaces import SkillResult, SkillStatus
from emb_task.catalog import SkillCatalog, validate_plan
from emb_task.executor import TaskExecutor
from emb_task.rule_planner import RuleBasedPlanner

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "configs" / "task"


def planner() -> RuleBasedPlanner:
    rules = yaml.safe_load((TASK / "humanoid_rules.yaml").read_text(encoding="utf-8"))
    return RuleBasedPlanner(rules["rules"], rules.get("aliases"), rules.get("derived"))


class HumanoidRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = SkillCatalog.load(TASK / "humanoid_skills.yaml")
        self.planner = planner()

    def steps(self, text: str) -> list[tuple[str, dict[str, Any]]]:
        plan = self.planner.plan(text, {})
        validate_plan(plan, self.catalog, {})
        return [(s.skill, dict(s.args)) for s in plan.steps]

    def test_cube_to_bowl_goes_to_counter(self) -> None:
        self.assertEqual(
            self.steps("把红色方块放到碗里"),
            [
                ("navigate_to", {"target": "table"}),
                ("pick", {"object": "cube"}),
                ("navigate_to", {"target": "counter"}),
                ("place", {"location": "bowl"}),
            ],
        )

    def test_english_and_other_locations(self) -> None:
        s = self.steps("put the cup on the table")
        self.assertEqual(s[2], ("navigate_to", {"target": "table"}))
        self.assertEqual(s[3], ("place", {"location": "table"}))
        s = self.steps("把杯子放到柜台上")
        self.assertEqual(s[3], ("place", {"location": "counter"}))

    def test_tidy_table_is_valid_long_plan(self) -> None:
        s = self.steps("收拾餐桌")
        self.assertEqual(len(s), 9)
        self.assertEqual(s[-1][0], "go_home")

    def test_derived_missing_value(self) -> None:
        p = RuleBasedPlanner(
            [
                {
                    "pattern": "去(?P<loc>\\S+)",
                    "steps": [{"skill": "navigate_to", "args": {"target": "{loc_place}"}}],
                }
            ],
            derived={"loc_place": {"bowl": "counter"}},
        )
        self.assertEqual(p.plan("去bowl", {}).steps[0].args["target"], "counter")
        with self.assertRaises(PlanningError):
            p.plan("去moon", {})

    def test_phone_phrasings_from_j3(self) -> None:
        # 黄金旅程 J3（家人在手机上说的话）里第一轮没解析出来的两句
        s = self.steps("把方块拿到餐桌")
        self.assertEqual([x[0] for x in s], ["navigate_to", "pick", "navigate_to", "place"])
        self.assertEqual(s[3], ("place", {"location": "table"}))
        self.assertEqual(self.steps("去电视柜"), [("navigate_to", {"target": "tv"})])

    def test_catalog_rejects_unknown_place(self) -> None:
        from emb_core.interfaces import Plan, PlanStep

        with self.assertRaises(PlanningError):
            validate_plan(Plan("x", (PlanStep("navigate_to", {"target": "garage"}),)), self.catalog)


class _Rec:
    def __init__(self, name: str, calls: list[str], fail: int = 0) -> None:
        self.name, self.calls, self.fail = name, calls, fail

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        self.calls.append(f"{self.name}({','.join(map(str, args.values()))})")
        if self.fail > 0:
            self.fail -= 1
            return SkillResult(SkillStatus.FAILED, "slipped")
        return SkillResult(SkillStatus.SUCCEEDED, "ok")


class HumanoidExecutorTest(unittest.TestCase):
    def test_retry_failed_pick(self) -> None:
        calls: list[str] = []
        cat = SkillCatalog.load(TASK / "humanoid_skills.yaml")
        skills = {n: _Rec(n, calls, fail=1 if n == "pick" else 0) for n in cat.names}
        ex = TaskExecutor(skills, cat, planner(), max_retries=1)  # type: ignore[arg-type]
        r = ex.run("把方块放到碗里")
        self.assertTrue(r.success, r.reason)
        self.assertEqual(calls.count("pick(cube)"), 2)
        self.assertEqual(calls[-1], "place(bowl)")


if __name__ == "__main__":
    unittest.main()
