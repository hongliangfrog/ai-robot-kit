"""能力盘点 2026-09-29：开 / 关 / 按的意图解析与编译、双臂大件编译、监控前置条件。"""

from __future__ import annotations

import unittest

from emb_core.errors import PlanningError
from emb_core.interfaces import PlanStep
from emb_task.generalist import GeneralistCompiler, Vocabulary
from emb_task.intent import RuleIntentParser
from emb_task.monitor import ExecutionMonitor

VOCAB = Vocabulary.from_dict(
    {
        "categories": {"盒子": "box", "鞋盒": "box", "碗": "bowl"},
        "surfaces": {"餐桌": "table", "柜台": "counter"},
        "places": {"沙发": "sofa"},
        "containers": ["bowl"],
    }
)
PARTS = {
    "drawer_1": {
        "kind": "drawer",
        "names": ["抽屉", "柜台抽屉"],
        "place": "counter",
        "opening": 0.0,
        "max_open": 0.25,
    },
    "door_1": {
        "kind": "door",
        "names": ["柜门"],
        "place": "counter",
        "opening": 1.2,
        "max_open": 1.4,
    },
    "light": {"kind": "button", "names": ["灯", "开关"], "place": "table"},
}


def compiler() -> GeneralistCompiler:
    c = GeneralistCompiler(VOCAB, {"table": "table", "counter": "counter"})
    c.parts = lambda: PARTS
    return c


class PartsTest(unittest.TestCase):
    def test_parse(self) -> None:
        p = RuleIntentParser()
        self.assertEqual(
            (p.parse("帮我打开抽屉").verb, p.parse("帮我打开抽屉").object), ("open", "抽屉")
        )
        self.assertEqual(p.parse("把柜门关上").verb, "close")
        self.assertEqual(
            (p.parse("按一下开关").verb, p.parse("按一下开关").object), ("press", "开关")
        )

    def test_compile_open_close_press(self) -> None:
        c = compiler()
        p = RuleIntentParser()
        out = c.compile(p.parse("打开抽屉"), [])
        self.assertEqual([s.skill for s in out.plan.steps], ["navigate_to", "open_part"])
        self.assertEqual(out.plan.steps[1].args, {"part_id": "drawer_1", "target": 0.25})
        out = c.compile(p.parse("把柜门关上"), [])
        self.assertEqual(out.plan.steps[1].args["target"], 0.0)
        out = c.compile(p.parse("按一下灯"), [])
        self.assertEqual([s.skill for s in out.plan.steps], ["navigate_to", "press_button"])
        with self.assertRaises(PlanningError):
            c.compile(p.parse("打开冰箱"), [])

    def test_large_object_uses_bimanual(self) -> None:
        c = compiler()
        objs = [
            {
                "id": "o1",
                "category": "box",
                "surface": "table",
                "dims_m": [0.30, 0.18, 0.10],
                "score": 1.0,
                "position": [1, 1, 0.8],
                "confidence": 1.0,
                "description": "大盒子",
            },
        ]
        out = c.compile(RuleIntentParser().parse("把鞋盒放到柜台上"), objs)
        self.assertIn("pick_bimanual", [s.skill for s in out.plan.steps])

    def test_monitor_preconditions(self) -> None:
        pre = ExecutionMonitor.preconditions
        self.assertIsNotNone(pre(PlanStep("open_part", {"part_id": "drawer_1"}), [], "o1", []))
        self.assertIsNone(pre(PlanStep("open_part", {"part_id": "drawer_1"}), [], None, []))
        self.assertIsNotNone(pre(PlanStep("pick_bimanual", {"object_id": "x"}), [], None, []))


if __name__ == "__main__":
    unittest.main()
