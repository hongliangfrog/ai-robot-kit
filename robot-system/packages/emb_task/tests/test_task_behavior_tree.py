"""行为树：节点语义、计划编译后的恢复、中断与断点续做（纯 Python，不依赖仿真）。"""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from typing import Any

from emb_core.interfaces import Plan, PlanStep, SkillResult, SkillStatus
from emb_task.behavior_tree import (
    Action,
    Blackboard,
    Condition,
    Fallback,
    MissionRunner,
    Recoveries,
    Retry,
    Sequence_,
    Status,
    plan_to_tree,
)


class Script:
    """按脚本返回结果的技能：`outcomes[skill]` 是依次返回的状态列表（用完后一直成功）。"""

    def __init__(self, outcomes: Mapping[str, list[str]] | None = None) -> None:
        self.outcomes = {k: list(v) for k, v in (outcomes or {}).items()}
        self.calls: list[str] = []

    def skill(self, name: str) -> Any:
        outer = self

        class _S:
            def execute(self, args: Mapping[str, Any]) -> SkillResult:
                outer.calls.append(f"{name}({','.join(map(str, args.values()))})")
                q = outer.outcomes.get(name, [])
                st = q.pop(0) if q else "ok"
                if st == "ok":
                    return SkillResult(SkillStatus.SUCCEEDED, "ok")
                if st == "abort":
                    return SkillResult(SkillStatus.ABORTED, "estop")
                return SkillResult(SkillStatus.FAILED, st)

        return _S()

    def skills(self, *names: str) -> dict[str, Any]:
        return {n: self.skill(n) for n in names}


PLAN = Plan(
    "把方块放到碗里",
    (
        PlanStep("navigate_to", {"target": "table"}),
        PlanStep("pick", {"object": "cube"}),
        PlanStep("navigate_to", {"target": "counter"}),
        PlanStep("place", {"location": "bowl"}),
    ),
)
ALL = ("navigate_to", "pick", "place", "look_around", "relocalize", "charge")


class NodeSemanticsTest(unittest.TestCase):
    def test_sequence_fallback_retry(self) -> None:
        sc = Script({"a": ["fail"], "b": ["fail", "fail"]})
        sk = sc.skills("a", "b", "c")
        bb = Blackboard()
        self.assertIs(Fallback("f", [Action(sk, "a"), Action(sk, "c")]).tick(bb), Status.SUCCESS)
        self.assertIs(Retry(Action(sk, "b"), 1).tick(bb), Status.FAILURE)  # 两次都失败
        self.assertIs(Retry(Action(sk, "b"), 1).tick(bb), Status.SUCCESS)  # 脚本用完 → 成功
        self.assertIs(
            Sequence_("s", [Action(sk, "c"), Condition("no", lambda _: False)]).tick(bb),
            Status.FAILURE,
        )
        self.assertEqual(bb.last_failure, "condition_failed: no")

    def test_abort_is_not_retried(self) -> None:
        sc = Script({"pick": ["abort"]})
        bb = Blackboard()
        st = Retry(Action(sc.skills("pick"), "pick"), 3).tick(bb)
        self.assertIs(st, Status.FAILURE)
        self.assertEqual(sc.calls, ["pick()"])
        self.assertTrue(bb.interrupt.startswith("aborted"))


class CompiledPlanTest(unittest.TestCase):
    def run_plan(
        self,
        sc: Script,
        holding: list[bool] | None = None,
        interrupts: Any = None,
        handlers: Any = None,
    ) -> tuple[Any, Script]:
        hold = list(holding or [])

        def still_holding(_: Blackboard) -> bool:
            return hold.pop(0) if hold else True

        tree = plan_to_tree(
            PLAN,
            sc.skills(*ALL),
            Recoveries(still_holding=still_holding, pick_attempts=2),
            interrupts=interrupts,
        )
        return MissionRunner(handlers or {}).run(tree, Blackboard()), sc

    def test_happy_path(self) -> None:
        r, sc = self.run_plan(Script())
        self.assertTrue(r.success)
        self.assertEqual(
            sc.calls, ["navigate_to(table)", "pick(cube)", "navigate_to(counter)", "place(bowl)"]
        )

    def test_missed_grasp_reperceives_and_retries(self) -> None:
        r, sc = self.run_plan(Script({"pick": ["grasp_missed", "grasp_missed"]}))
        self.assertTrue(r.success)
        self.assertEqual(sc.calls.count("pick(cube)"), 3)
        self.assertEqual(sc.calls.count("look_around()"), 2)

    def test_pick_gives_up_after_attempts(self) -> None:
        r, sc = self.run_plan(Script({"pick": ["grasp_missed"] * 5}))
        self.assertFalse(r.success)
        self.assertIn("grasp_missed", r.reason)
        self.assertNotIn("place(bowl)", sc.calls)

    def test_navigation_failure_relocalizes(self) -> None:
        r, sc = self.run_plan(Script({"navigate_to": ["timeout"]}))
        self.assertTrue(r.success)
        self.assertEqual(sc.calls[:3], ["navigate_to(table)", "relocalize()", "navigate_to(table)"])

    def test_drop_in_transit_goes_back(self) -> None:
        r, sc = self.run_plan(Script(), holding=[False])
        self.assertTrue(r.success)
        self.assertEqual(
            sc.calls[-4:],
            ["navigate_to(table)", "pick(cube)", "navigate_to(counter)", "place(bowl)"],
        )

    def test_low_battery_interrupt_and_resume_from_last_navigation(self) -> None:
        """第一次导航后电量跌破阈值：回充，然后从最近的导航步（去餐桌）继续。"""
        level = {"soc": 1.0}
        sc = Script()

        drained = {"done": False}

        def interrupts(_: Blackboard) -> str:
            # 第一次导航完成后电量跌破阈值（只发生一次；充电后不再跌）
            if "navigate_to(table)" in sc.calls and not drained["done"]:
                level["soc"], drained["done"] = 0.1, True
            return "low_battery: 0.10" if level["soc"] < 0.2 else ""

        charge = sc.skill("charge")

        class Charger:
            def execute(self, args: Mapping[str, Any]) -> SkillResult:
                level["soc"] = 0.9
                return charge.execute(args)

        def charge_tree(_: Blackboard) -> Any:
            return Sequence_("recharge", [Action({"charge": Charger()}, "charge")])

        r, _ = self.run_plan(sc, interrupts=interrupts, handlers={"low_battery": charge_tree})
        self.assertTrue(r.success, r.reason)
        self.assertEqual(r.interrupts, ["low_battery: 0.10"])
        self.assertEqual(
            sc.calls,
            [
                "navigate_to(table)",
                "charge()",
                "navigate_to(table)",
                "pick(cube)",
                "navigate_to(counter)",
                "place(bowl)",
            ],
        )

    def test_unhandled_interrupt_stops(self) -> None:
        r, sc = self.run_plan(Script(), interrupts=lambda _: "human_stop: 按下停止")
        self.assertFalse(r.success)
        self.assertEqual(sc.calls, [])
        self.assertEqual(r.interrupts, ["human_stop: 按下停止"])


if __name__ == "__main__":
    unittest.main()
