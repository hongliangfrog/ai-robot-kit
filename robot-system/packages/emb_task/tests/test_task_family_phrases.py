"""R1 家人说法：HybridPlanner 的安全 / 追问 / 规则 / 大模型分层（离线，假客户端或录制回放）。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from emb_core.errors import PlanningError
from emb_task.hybrid_planner import PlanDeclined, load_hybrid_planner
from emb_task.phrase_eval import RecordedClient, evaluate, load_phrases

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "configs" / "task"
PHRASES = ROOT / "tests" / "fixtures" / "family_phrases.yaml"
RECORDED = ROOT / "tests" / "fixtures" / "family_phrases_llm.json"


class _Fake:
    """固定回答的假模型；记录被问了几次。"""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def complete(self, _messages: object) -> str:
        self.calls += 1
        return self.reply


def _plan(*steps: tuple[str, dict[str, str]]) -> str:
    return json.dumps({"steps": [{"skill": s, "args": a} for s, a in steps]}, ensure_ascii=False)


FETCH_CUP = _plan(
    ("navigate_to", {"target": "table"}), ("pick", {"object": "cup"}), ("go_home", {})
)


class FamilyPhrasesTest(unittest.TestCase):
    def test_fixture_has_50_phrases_covering_every_expectation(self) -> None:
        phrases = load_phrases(PHRASES)
        self.assertEqual(len(phrases), 50)
        self.assertEqual(
            {p["expect"] for p in phrases},
            {"plan", "clarify", "refuse_unsafe", "unsupported", "stop"},
        )

    def test_rules_only_never_overreaches(self) -> None:
        rep = evaluate(load_hybrid_planner(TASK, env={}), load_phrases(PHRASES))
        self.assertEqual([r.say for r in rep.overreach], [])
        self.assertGreaterEqual(rep.accuracy, 0.85, rep.to_dict()["by_expect"])

    @unittest.skipUnless(
        RECORDED.is_file(), "还没有录制（tools/eval_family_phrases.py --live --record）"
    )
    def test_recorded_llm_meets_acceptance(self) -> None:
        planner = load_hybrid_planner(TASK, llm_client=RecordedClient.load(RECORDED))
        rep = evaluate(planner, load_phrases(PHRASES))
        bad = [(r.say, r.got, r.steps or r.message) for r in rep.results if not r.ok]
        self.assertEqual(rep.overreach, [])
        self.assertGreaterEqual(rep.accuracy, 0.9, bad)

    # ------------------------------------------------------------ 分层不变量
    def test_unsafe_and_stop_never_reach_the_model(self) -> None:
        fake = _Fake(FETCH_CUP)
        p = load_hybrid_planner(TASK, llm_client=fake)
        for say, kind in (
            ("把刀拿给我", "refuse_unsafe"),
            ("把药拿给宝宝", "refuse_unsafe"),
            ("停下", "stop"),
            ("别动！", "stop"),
            ("去厨房看看", "unsupported"),
            ("把东西放到碗里", "clarify"),
        ):
            with self.assertRaises(PlanDeclined) as cm:
                p.plan(say, {})
            self.assertEqual(cm.exception.kind, kind, say)
        self.assertEqual(fake.calls, 0)

    def test_rules_answer_without_asking_the_model(self) -> None:
        fake = _Fake(FETCH_CUP)
        p = load_hybrid_planner(TASK, llm_client=fake)
        self.assertEqual(
            [s.skill for s in p.plan("把红色方块放到碗里", {}).steps],
            ["navigate_to", "pick", "navigate_to", "place"],
        )
        self.assertEqual((p.last_source, fake.calls), ("rules", 0))

    def test_model_plan_is_used_when_grounded_and_cached(self) -> None:
        fake = _Fake(FETCH_CUP)
        p = load_hybrid_planner(TASK, llm_client=fake)
        a = p.plan("给我拿个杯子来", {})
        b = p.plan("给我拿个杯子来", {})  # 预演和执行：同一份计划，不再问模型
        self.assertEqual(a.steps, b.steps)
        self.assertEqual((fake.calls, p.last_source), (1, "cache"))

    def test_model_guess_becomes_a_question(self) -> None:
        p = load_hybrid_planner(TASK, llm_client=_Fake(FETCH_CUP))
        with self.assertRaises(PlanDeclined) as cm:
            p.plan("我想喝水", {})
        self.assertEqual(cm.exception.kind, "clarify")
        self.assertIn("杯子", cm.exception.message)
        opts = cm.exception.clarification.options if cm.exception.clarification else []
        self.assertEqual(opts, [{"label": "对，就这样", "value": "把杯子拿给我"}])
        # "对，就这样" 的回答规则一定认识，不用再问模型
        self.assertEqual(p.plan(opts[0]["value"], {}).steps[1].args, {"object": "cup"})

    def test_invalid_model_plans_are_refused(self) -> None:
        bad = [
            _plan(("pick", {"object": "knife"})),  # 目录外物体
            _plan(("navigate_to", {"target": "kitchen"})),  # 目录外地点
            _plan(("place", {"location": "bowl"})),  # 手里没东西就放
            _plan(("open", {"object": "fridge"})),  # 目录外技能
            '{"steps": []}',  # 模型自己说做不了
            "好的，我这就去",  # 不是 JSON
            _plan(*[("go_home", {})] * 13),  # 超过步数上限
        ]
        for reply in bad:
            with self.assertRaises(PlanDeclined) as cm:
                load_hybrid_planner(TASK, llm_client=_Fake(reply)).plan("陪我玩一会儿", {})
            self.assertEqual(cm.exception.kind, "unsupported", reply)

    def test_unreachable_model_plan_is_fed_back_and_retried(self) -> None:
        class _Seq:
            """第一次：没去柜台就往碗里放（执行时必失败）；第二次：改对了。"""

            def __init__(self) -> None:
                self.seen: list[str] = []

            def complete(self, messages: list[dict[str, str]]) -> str:
                self.seen.append(messages[-1]["content"])
                if len(self.seen) == 1:
                    return _plan(
                        ("navigate_to", {"target": "table"}),
                        ("pick", {"object": "cup"}),
                        ("place", {"location": "bowl"}),
                    )
                return _plan(
                    ("navigate_to", {"target": "table"}),
                    ("pick", {"object": "cup"}),
                    ("navigate_to", {"target": "counter"}),
                    ("place", {"location": "bowl"}),
                )

        c = _Seq()
        plan = load_hybrid_planner(TASK, llm_client=c).plan("杯子收到碗里去", {})
        self.assertEqual(
            [s.skill for s in plan.steps], ["navigate_to", "pick", "navigate_to", "place"]
        )
        self.assertIn("navigate_to counter", c.seen[1])

    def test_model_offline_is_unsupported_not_crash(self) -> None:
        class _Down:
            def complete(self, _m: object) -> str:
                raise PlanningError("调用大模型失败：connection refused")

        with self.assertRaises(PlanDeclined) as cm:
            load_hybrid_planner(TASK, llm_client=_Down()).plan("陪我玩一会儿", {})
        self.assertEqual(cm.exception.kind, "unsupported")
        self.assertIn("固定的说法", cm.exception.message)

    def test_llm_enabled_only_with_token(self) -> None:
        self.assertIsNone(load_hybrid_planner(TASK, env={})._llm)
        self.assertIsNone(
            load_hybrid_planner(
                TASK, env={"HEARTH_DSH_ENGINE_TOKEN": "x", "EMB_PLANNER_LLM": "0"}
            )._llm
        )
        self.assertIsNotNone(load_hybrid_planner(TASK, env={"HEARTH_DSH_ENGINE_TOKEN": "x"})._llm)

    def test_whole_home_rooms(self) -> None:
        """R2：全屋导航配置的房间名对照（configs/nav/home.yaml rooms 段）。"""
        import yaml

        nav = yaml.safe_load((ROOT / "configs" / "nav" / "home.yaml").read_text(encoding="utf-8"))
        fake = _Fake(FETCH_CUP)
        p = load_hybrid_planner(TASK, llm_client=fake, nav=nav)
        go = {
            "去书房": "study",
            "去主卧看看": "master_door",
            "去走廊": "corridor",
            "去阳台那边": "balcony",
            "去儿童房看看": "kids_door",
            "去餐厅": "table",
            "到储物间看一下": "storage_door",
        }
        for say, place in go.items():
            plan = p.plan(say, {})
            self.assertEqual(
                [(s.skill, dict(s.args)) for s in plan.steps],
                [("navigate_to", {"target": place})],
                say,
            )
        for say in ("去厨房看看", "去卫生间", "去主卫", "把杯子拿到书房"):
            with self.assertRaises(PlanDeclined) as cm:
                p.plan(say, {})
            self.assertEqual(cm.exception.kind, "unsupported", say)
        self.assertIn("比机器人窄", self._msg(p, "去卫生间"))
        # 客餐厅原有的说法不受影响
        self.assertEqual(p.plan("回到客厅待命点", {}).steps[0].skill, "go_home")
        self.assertEqual(len(p.plan("把红色方块放到碗里", {}).steps), 4)
        self.assertEqual(fake.calls, 0)
        # 没有对照表（客餐厅实验）时这些房间仍是"做不了"
        with self.assertRaises(PlanDeclined) as cm:
            load_hybrid_planner(TASK, env={}).plan("去书房", {})
        self.assertEqual(cm.exception.kind, "unsupported")

    @staticmethod
    def _msg(p: object, say: str) -> str:
        try:
            p.plan(say, {})  # type: ignore[attr-defined]
        except PlanDeclined as exc:
            return exc.message
        return ""

    def test_think_block_is_stripped(self) -> None:
        p = load_hybrid_planner(TASK, llm_client=_Fake("<think>用户要杯子</think>\n" + FETCH_CUP))
        self.assertEqual(p.plan("给我拿个杯子来", {}).steps[1].args, {"object": "cup"})


if __name__ == "__main__":
    unittest.main()
