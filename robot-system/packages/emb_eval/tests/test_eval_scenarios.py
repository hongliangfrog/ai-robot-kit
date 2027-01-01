"""场景回归集（差距 v7 G8）：加载 / 校验、运行器默认判定、汇总、从飞行记录生成草稿。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from emb_core.errors import ConfigError
from emb_eval.scenarios import Runner, Scenario, from_flight_record, load, summarize

ROOT = Path(__file__).resolve().parents[3]


class ScenariosTest(unittest.TestCase):
    def test_load_repo_scenarios(self) -> None:
        sc = load(ROOT / "configs" / "scenarios" / "living_room_general.yaml")
        self.assertGreaterEqual(len(sc), 7)
        c3 = next(s for s in sc if s.id == "C3_red_ambiguous")
        self.assertEqual((c3.answer_contains, c3.expect["kind"]), ("中等", "on"))

    def test_schema_errors(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.yaml"
            p.write_text(
                "scenarios:\n  - {id: a, instruction: x, expect: {kind: fly}, oops: 1}\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError) as cm:
                load(p)
            self.assertIn("fly", str(cm.exception))
            self.assertIn("oops: 未知字段", str(cm.exception))
            p.write_text(
                "scenarios:\n  - {id: a, instruction: x, expect: {kind: success}}\n"
                "  - {id: a, instruction: y, expect: {kind: success}}\n",
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load(p)

    def test_runner_default_judges_and_summary(self) -> None:
        sc = [
            Scenario("ok", "回家", {"kind": "success"}, "去"),
            Scenario("rej", "唱歌", {"kind": "reject"}, "拒绝"),
            Scenario("ask", "红的", {"kind": "ask"}, "追问"),
            Scenario("on", "放", {"kind": "on", "object": "a", "surface": "t"}, "搬运"),
            Scenario("boom", "x", {"kind": "success"}, "异常"),
        ]
        results = {
            "ok": (SimpleNamespace(success=True, reason="completed"), ""),
            "rej": (SimpleNamespace(success=False, reason="planning_failed: 没听懂"), ""),
            "ask": (SimpleNamespace(success=False, reason="needs_clarification"), "哪一个？"),
            "on": (SimpleNamespace(success=True, reason="completed"), ""),
        }
        resets: list[str] = []

        def execute(s: Scenario):  # type: ignore[no-untyped-def]
            if s.id == "boom":
                raise RuntimeError("仿真崩了")
            return results[s.id]

        r = Runner(lambda s: resets.append(s.id), execute, judge=lambda s, res: (False, "放歪了"))
        out = r.run(sc)
        self.assertEqual(
            {x.id: x.ok for x in out},
            {"ok": True, "rej": True, "ask": True, "on": False, "boom": False},
        )
        self.assertIn("仿真崩了", next(x for x in out if x.id == "boom").detail)
        self.assertEqual(resets, [s.id for s in sc])
        summ = summarize(out)
        self.assertEqual(
            (summ["passed"], summ["total"], sorted(summ["failed"])), (3, 5, ["boom", "on"])
        )
        only = r.run(sc, only=["ask"])
        self.assertEqual([x.id for x in only], ["ask"])

    def test_draft_from_flight_record(self) -> None:
        rec = SimpleNamespace(
            path="/fr/20260929_ab_pick",
            meta={
                "instruction": "把黄色的方块放到柜台上",
                "reason": "pick_object: grasp_missed",
                "explanation": {"code": "E-MAN-002"},
            },
        )
        d = from_flight_record(rec)
        self.assertEqual(d["instruction"], "把黄色的方块放到柜台上")
        self.assertIn("E-MAN-002", d["capability"])
        self.assertIn("regression", d["tags"])


if __name__ == "__main__":
    unittest.main()
