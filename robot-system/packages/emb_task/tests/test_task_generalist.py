"""通用能力层（ADR-0023）：意图解析、指代消解、计划编译、追问。纯数据，不依赖仿真。"""

from __future__ import annotations

import unittest
from pathlib import Path

import yaml

from emb_core.errors import PlanningError
from emb_task.generalist import GeneralistCompiler, Vocabulary
from emb_task.grounding import ground, parse_reference
from emb_task.intent import Intent, LLMIntentParser, RuleIntentParser

ROOT = Path(__file__).resolve().parents[3]
VOCAB = Vocabulary.from_dict(
    yaml.safe_load((ROOT / "configs/task/generalist.yaml").read_text(encoding="utf-8"))
)
SURF_PLACE = {"table": "table", "counter": "counter", "desk": "desk_work", "tv_stand": "tv"}

# 场景图快照：两个杯子（绿 / 红）在餐桌，一个红方块、一个黄方块在餐桌，碗在柜台，紫盒子在书桌
OBJS = [
    {
        "id": "obj_1",
        "category": "cube",
        "color": "red",
        "size": "small",
        "surface": "table",
        "position": [2.46, 8.42, 0.77],
        "confidence": 1.0,
        "description": "小的红色方块（table上）",
    },
    {
        "id": "obj_2",
        "category": "cup",
        "color": "green",
        "size": "medium",
        "surface": "table",
        "position": [2.26, 8.40, 0.78],
        "confidence": 1.0,
        "description": "中等的绿色杯子（table上）",
    },
    {
        "id": "obj_3",
        "category": "cup",
        "color": "red",
        "size": "medium",
        "surface": "table",
        "position": [2.56, 8.42, 0.78],
        "confidence": 1.0,
        "description": "中等的红色杯子（table上）",
    },
    {
        "id": "obj_4",
        "category": "object",
        "color": "yellow",
        "size": "small",
        "surface": "table",
        "position": [2.36, 8.44, 0.77],
        "confidence": 1.0,
        "description": "小的黄色东西（table上）",
    },
    {
        "id": "obj_5",
        "category": "bowl",
        "color": "blue",
        "size": "medium",
        "surface": "counter",
        "position": [0.53, 7.52, 0.94],
        "confidence": 1.0,
        "description": "中等的蓝色碗（counter上）",
    },
    {
        "id": "obj_6",
        "category": "object",
        "color": "purple",
        "size": "small",
        "surface": "desk",
        "position": [0.62, 2.40, 0.76],
        "confidence": 1.0,
        "description": "小的紫色东西（desk上）",
    },
]


class IntentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.p = RuleIntentParser()

    def test_variants_of_move(self) -> None:
        for text, obj, tgt in [
            ("把红色方块放到碗里", "红色方块", "碗"),
            ("帮我把那个红色的小方块扔到碗里去", "红色的小方块", "碗"),
            ("请把杯子放在柜台上吧", "杯子", "柜台"),
            ("麻烦将绿杯子挪到书桌上，谢谢", "绿杯子", "书桌"),
            ("拿起黄色方块放到柜台", "黄色方块", "柜台"),
            ("红杯子放到柜台上", "红杯子", "柜台"),
        ]:
            with self.subTest(text=text):
                it = self.p.parse(text)
                self.assertEqual((it.verb, it.object, it.target), ("move", obj, tgt))

    def test_other_verbs(self) -> None:
        cases = {
            "回家": ("home", "", ""),
            "去沙发那边": ("goto", "", "沙发"),
            "收拾一下餐桌": ("tidy", "", "餐桌"),
            "杯子在哪": ("find", "杯子", ""),
            "找一下紫色的盒子": ("find", "紫色的盒子", ""),
            "把绿杯子拿给我": ("fetch", "绿杯子", ""),
            "把它放回去": ("put_back", "它", ""),
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                it = self.p.parse(text)
                self.assertEqual((it.verb, it.object, it.target), want)

    def test_counts(self) -> None:
        self.assertEqual(self.p.parse("把所有杯子放到柜台上").count, -1)
        self.assertEqual(self.p.parse("把杯子都放到柜台上").count, -1)
        self.assertEqual(self.p.parse("把两个方块放到碗里").count, 2)

    def test_rejects_nonsense(self) -> None:
        for text in ("给我唱首歌", "", "今天天气怎么样"):
            with self.subTest(text=text), self.assertRaises(PlanningError):
                self.p.parse(text)

    def test_llm_parser_schema_and_fallback(self) -> None:
        class Fake:
            def __init__(self, reply: str) -> None:
                self.reply, self.calls = reply, 0

            def complete(self, msgs):  # type: ignore[no-untyped-def]
                self.calls += 1
                return self.reply

        good = Fake('{"verb": "move", "object": "红色的那个", "target": "碗", "count": 1}')
        it = LLMIntentParser(good).parse("能不能麻烦你把红色的那个弄进碗里")
        self.assertEqual(
            (it.verb, it.object, it.target, it.source), ("move", "红色的那个", "碗", "llm")
        )
        # 规则能懂的不调用模型
        rule_first = Fake("{}")
        LLMIntentParser(rule_first).parse("回家")
        self.assertEqual(rule_first.calls, 0)
        # 模型输出非法 verb / 非 JSON → 听不懂，不执行
        for bad in (
            '{"verb": "dance"}',
            "我觉得应该……",
            '{"verb": "unknown", "reason": "不是机器人能做的"}',
        ):
            with self.subTest(bad=bad), self.assertRaises(PlanningError):
                LLMIntentParser(Fake(bad)).parse("给我跳个舞")


class GroundingTest(unittest.TestCase):
    def ref(self, text: str):  # type: ignore[no-untyped-def]
        return parse_reference(text, VOCAB.categories, VOCAB.surfaces)

    def test_parse_reference(self) -> None:
        r = self.ref("餐桌上那个红色的小杯子")
        self.assertEqual((r.category, r.color, r.size, r.surface), ("cup", "red", "small", "table"))
        self.assertEqual(self.ref("obj_3").object_id, "obj_3")
        self.assertEqual(self.ref("左边的杯子").side, "left")

    def test_unique_by_color(self) -> None:
        self.assertEqual(ground(self.ref("红杯子"), OBJS).object_id, "obj_3")
        self.assertEqual(ground(self.ref("绿色的杯子"), OBJS).object_id, "obj_2")

    def test_ambiguous_asks(self) -> None:
        g = ground(self.ref("杯子"), OBJS)
        self.assertEqual(g.status, "ambiguous")
        self.assertIn("哪一个", g.question)
        self.assertEqual({c["id"] for c in g.candidates[:2]}, {"obj_2", "obj_3"})

    def test_unregistered_object_by_attribute(self) -> None:
        # 黄色的东西没有类别（原型库不认识），说"黄色方块"仍能指到它（类别未知时只靠属性）
        self.assertEqual(ground(self.ref("黄色方块"), OBJS).object_id, "obj_4")
        self.assertEqual(ground(self.ref("紫色的东西"), OBJS).object_id, "obj_6")

    def test_side_disambiguates(self) -> None:
        robot = (2.46, 8.0, 1.5708)  # 面朝北：x 小 = 左
        self.assertEqual(ground(self.ref("左边的杯子"), OBJS, robot).object_id, "obj_2")
        self.assertEqual(ground(self.ref("右边的杯子"), OBJS, robot).object_id, "obj_3")

    def test_detection_score_does_not_resolve_ambiguity(self) -> None:
        # 回归：未注册物体检测分数低（0.5），不能因此让已知物体"赢"，必须追问
        objs = [dict(OBJS[0], confidence=0.99), dict(OBJS[2], category="object", confidence=0.5)]
        self.assertEqual(ground(self.ref("红色的东西"), objs).status, "ambiguous")

    def test_not_found(self) -> None:
        self.assertEqual(ground(self.ref("白色的杯子"), OBJS).status, "not_found")


class CompilerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.c = GeneralistCompiler(VOCAB, SURF_PLACE)
        self.p = RuleIntentParser()

    def compile(self, text: str, objs=OBJS, **kw):  # type: ignore[no-untyped-def]
        return self.c.compile(self.p.parse(text), objs, **kw)

    @staticmethod
    def skills(comp):  # type: ignore[no-untyped-def]
        return [(s.skill, dict(s.args)) for s in comp.plan.steps]

    def test_move_into_container(self) -> None:
        comp = self.compile("把红色方块放到碗里")
        self.assertEqual(
            self.skills(comp),
            [
                ("navigate_to", {"target": "table"}),
                ("pick_object", {"object_id": "obj_1"}),
                ("navigate_to", {"target": "counter"}),
                ("place_on", {"surface": "counter", "near": "obj_5"}),
            ],
        )

    def test_move_unregistered_across_surfaces(self) -> None:
        comp = self.compile("把书桌上那个紫色的东西拿到餐桌上")
        self.assertEqual(
            self.skills(comp),
            [
                ("navigate_to", {"target": "desk_work"}),
                ("pick_object", {"object_id": "obj_6"}),
                ("navigate_to", {"target": "table"}),
                ("place_on", {"surface": "table"}),
            ],
        )

    def test_ambiguity_returns_question(self) -> None:
        comp = self.compile("把杯子放到柜台上")
        self.assertIsNone(comp.plan)
        self.assertEqual(comp.clarification.slot, "object")
        self.assertEqual({o["value"] for o in comp.clarification.options[:2]}, {"obj_2", "obj_3"})
        # 用户回答 obj_3 后能编译
        comp2 = self.c.compile(Intent("move", "obj_3", "柜台"), OBJS)
        self.assertEqual(self.skills(comp2)[1], ("pick_object", {"object_id": "obj_3"}))

    def test_all_objects(self) -> None:
        comp = self.compile("把所有杯子放到柜台上")
        picks = [a["object_id"] for s, a in self.skills(comp) if s == "pick_object"]
        self.assertEqual(sorted(picks), ["obj_2", "obj_3"])

    def test_not_seen_searches_first(self) -> None:
        comp = self.compile("把瓶子放到餐桌上")
        self.assertEqual(
            [s for s, _ in self.skills(comp)], ["look_at", "look_at"]
        )  # 常识：柜台、餐桌
        self.assertEqual(comp.bindings.get("__replan__"), "1")
        comp2 = self.compile("把瓶子放到餐桌上", searched=True)
        self.assertIsNone(comp2.plan)
        self.assertIn("哪个台面", comp2.clarification.question)

    def test_tidy_uses_home_table(self) -> None:
        comp = self.compile("收拾一下餐桌")
        places = [(s, a) for s, a in self.skills(comp) if s == "place_on"]
        # 杯子 → 柜台；方块 → 碗；黄色未知物 → 默认柜台
        self.assertIn(("place_on", {"surface": "counter", "near": "obj_5"}), places)
        self.assertEqual(sum(1 for s, a in places if a == {"surface": "counter"}), 3)

    def test_goto_find_home(self) -> None:
        self.assertEqual(self.skills(self.compile("去沙发")), [("navigate_to", {"target": "sofa"})])
        self.assertEqual(self.skills(self.compile("回家")), [("go_home", {})])
        comp = self.compile("绿色的杯子在哪")
        self.assertEqual(self.skills(comp), [("navigate_to", {"target": "table"})])
        self.assertTrue(comp.notes)

    def test_missing_target_asks(self) -> None:
        comp = self.c.compile(Intent("move", "红杯子", ""), OBJS)
        self.assertEqual(comp.clarification.slot, "target")

    def test_container_excluded_from_all(self) -> None:
        objs = OBJS + [
            {
                "id": "obj_7",
                "category": "bowl",
                "color": "white",
                "size": "medium",
                "surface": "table",
                "position": [2.0, 8.5, 0.77],
                "confidence": 1.0,
                "description": "白碗",
            }
        ]
        comp = self.c.compile(Intent("move", "红色方块", "蓝色的碗"), objs)
        self.assertEqual(
            self.skills(comp)[-1], ("place_on", {"surface": "counter", "near": "obj_5"})
        )


if __name__ == "__main__":
    unittest.main()
