from __future__ import annotations

import json
import unittest
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from emb_core.errors import ConfigError, PlanningError
from emb_core.interfaces import Plan, PlanStep, SkillResult, SkillStatus
from emb_task import (
    LLMPlanner,
    RuleBasedPlanner,
    SkillCatalog,
    TaskExecutor,
    parse_plan_json,
    validate_plan,
)

ROOT = Path(__file__).resolve().parents[3]
CATALOG = SkillCatalog.load(ROOT / "configs" / "task" / "skills.yaml")


def plan(*steps: tuple[str, dict[str, Any]]) -> Plan:
    return Plan("test", tuple(PlanStep(s, a) for s, a in steps))


class TestValidation(unittest.TestCase):
    def test_valid_plan_final_state(self) -> None:
        p = plan(
            ("navigate_to", {"target": "table"}),
            ("pick", {"object": "cup"}),
            ("place", {"location": "sink"}),
        )
        self.assertEqual(validate_plan(p, CATALOG), {"at": "table", "holding": None})

    def test_rejections(self) -> None:
        cases = [
            (plan(("fly", {})), "未知技能"),
            (plan(("pick", {})), "缺少必填参数"),
            (plan(("pick", {"object": 3})), "应为 str"),
            (plan(("place", {"location": "moon"})), "不在允许值"),
            (plan(("pick", {"object": "cup", "speed": 1})), "未知参数"),
            (plan(("place", {"location": "sink"})), "应非空"),  # 没拿东西就放
            (plan(("pick", {"object": "a"}), ("pick", {"object": "b"})), "应为空"),  # 手里已有东西
            (Plan("x", ()), "计划为空"),
        ]
        for p, msg in cases:
            with self.assertRaises(PlanningError) as ctx:
                validate_plan(p, CATALOG)
            self.assertIn(msg, str(ctx.exception))

    def test_bad_catalog(self) -> None:
        with self.assertRaises(ConfigError):
            SkillCatalog.from_dict({"skills": {}})
        with self.assertRaises(ConfigError):
            SkillCatalog.from_dict({"skills": {"a": {"params": {"x": {"type": "complex"}}}}})


class TestRulePlanner(unittest.TestCase):
    def planner(self) -> RuleBasedPlanner:
        import yaml

        cfg = yaml.safe_load(
            (ROOT / "configs" / "task" / "planner_rules.yaml").read_text(encoding="utf-8")
        )
        return RuleBasedPlanner(cfg["rules"], cfg["aliases"])

    def test_chinese_instruction(self) -> None:
        p = self.planner().plan("把杯子放到水槽", {})
        self.assertEqual(
            [s.skill for s in p.steps], ["navigate_to", "pick", "navigate_to", "place"]
        )
        self.assertEqual(p.steps[1].args, {"object": "cup"})
        self.assertEqual(p.steps[3].args, {"location": "sink"})
        validate_plan(p, CATALOG)

    def test_english_and_unknown(self) -> None:
        p = self.planner().plan("Put the cube in the bowl", {})
        self.assertEqual(p.steps[0].args, {"object": "cube"})
        with self.assertRaises(PlanningError):
            self.planner().plan("唱首歌", {})


class FakeLLM:
    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[Mapping[str, str]]] = []

    def complete(self, messages: Sequence[Mapping[str, str]]) -> str:
        self.calls.append(list(messages))
        return self.replies.pop(0)


GOOD = json.dumps(
    {
        "steps": [
            {"skill": "pick", "args": {"object": "cup"}},
            {"skill": "place", "args": {"location": "sink"}},
        ]
    }
)


class TestLLMPlanner(unittest.TestCase):
    def test_parse_formats(self) -> None:
        self.assertEqual(len(parse_plan_json(f"```json\n{GOOD}\n```", "x").steps), 2)
        for bad in (
            "好的，计划如下：" + GOOD,
            '{"steps": "pick"}',
            '{"steps": [], "reason": "做不到"}',
        ):
            with self.assertRaises(PlanningError):
                parse_plan_json(bad, "x")

    def test_retries_with_feedback(self) -> None:
        bad = json.dumps(
            {"steps": [{"skill": "place", "args": {"location": "sink"}}]}
        )  # 违反前置条件
        llm = FakeLLM([bad, "not json", GOOD])
        p = LLMPlanner(llm, CATALOG, max_attempts=3).plan("把杯子放进水槽", {})
        self.assertEqual(len(p.steps), 2)
        self.assertEqual(len(llm.calls), 3)
        self.assertIn("不合法", llm.calls[1][-1]["content"])
        self.assertIn("pick(object: str)", llm.calls[0][0]["content"])  # 提示词包含技能目录

    def test_gives_up(self) -> None:
        with self.assertRaises(PlanningError):
            LLMPlanner(FakeLLM(["x", "y"]), CATALOG, max_attempts=2).plan("?", {})


class CountingSkill:
    def __init__(self, name: str, outcomes: Sequence[SkillStatus]) -> None:
        self.name = name
        self.outcomes = list(outcomes)
        self.calls = 0

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        self.calls += 1
        status = self.outcomes.pop(0) if self.outcomes else SkillStatus.SUCCEEDED
        return SkillResult(status, "ok" if status is SkillStatus.SUCCEEDED else "grasp_missed")


class StaticPlanner:
    def __init__(self, *plans: Plan) -> None:
        self.plans = list(plans)
        self.contexts: list[Mapping[str, Any]] = []

    def plan(self, instruction: str, context: Mapping[str, Any]) -> Plan:
        self.contexts.append(context)
        return self.plans.pop(0)


class TestExecutor(unittest.TestCase):
    PICK_PLACE = plan(("pick", {"object": "cup"}), ("place", {"location": "sink"}))

    def skills(self, pick: Sequence[SkillStatus] = ()) -> dict[str, CountingSkill]:
        return {
            "pick": CountingSkill("pick", pick),
            "place": CountingSkill("place", []),
            "navigate_to": CountingSkill("navigate_to", []),
            "go_home": CountingSkill("go_home", []),
        }

    def test_success_with_retry(self) -> None:
        skills = self.skills([SkillStatus.FAILED])
        r = TaskExecutor(skills, CATALOG, StaticPlanner(self.PICK_PLACE), max_retries=1).run("x")
        self.assertTrue(r.success, r.reason)
        self.assertEqual(skills["pick"].calls, 2)
        self.assertEqual(r.steps[0].attempts, 2)

    def test_planning_error_in_skill_is_a_step_failure(self) -> None:
        """加固第 3 轮：技能内部抛出的 PlanningError（逆解失败）按"该步失败"重试，不打断整个任务。"""
        from emb_core.errors import HardwareError, PlanningError

        skills = self.skills()
        calls = {"n": 0}
        inner = skills["pick"].execute

        def flaky(args: Mapping[str, Any]) -> SkillResult:
            calls["n"] += 1
            if calls["n"] == 1:
                raise PlanningError("逆运动学失败")
            return inner(args)

        skills["pick"].execute = flaky  # type: ignore[method-assign]
        r = TaskExecutor(skills, CATALOG, StaticPlanner(self.PICK_PLACE), max_retries=1).run("x")
        self.assertTrue(r.success, r.reason)
        self.assertEqual(calls["n"], 2)

        def broken(args: Mapping[str, Any]) -> SkillResult:
            raise HardwareError("总线掉线")

        skills2 = self.skills()
        skills2["pick"].execute = broken  # type: ignore[method-assign]
        with self.assertRaises(HardwareError):  # 设备异常必须向上（进入安全停止路径）
            TaskExecutor(skills2, CATALOG, StaticPlanner(self.PICK_PLACE)).run("x")

    def test_abort_is_not_retried(self) -> None:
        skills = self.skills([SkillStatus.ABORTED])
        r = TaskExecutor(skills, CATALOG, StaticPlanner(self.PICK_PLACE), max_retries=3).run("x")
        self.assertFalse(r.success)
        self.assertTrue(r.reason.startswith("aborted_at_step_1"))
        self.assertEqual(skills["pick"].calls, 1)
        self.assertEqual(skills["place"].calls, 0)

    def test_replan_after_failure(self) -> None:
        skills = self.skills([SkillStatus.FAILED, SkillStatus.FAILED])
        planner = StaticPlanner(self.PICK_PLACE, self.PICK_PLACE)
        r = TaskExecutor(skills, CATALOG, planner, max_retries=1, max_replans=1).run("x")
        self.assertTrue(r.success, r.reason)
        self.assertEqual(r.replans, 1)
        self.assertEqual(planner.contexts[1]["failure"]["reason"], "grasp_missed")

    def test_invalid_plan_rejected_before_execution(self) -> None:
        skills = self.skills()
        r = TaskExecutor(skills, CATALOG, StaticPlanner(plan(("place", {"location": "sink"})))).run(
            "x"
        )
        self.assertFalse(r.success)
        self.assertTrue(r.reason.startswith("planning_failed"))
        self.assertEqual(skills["place"].calls, 0)


if __name__ == "__main__":
    unittest.main()
