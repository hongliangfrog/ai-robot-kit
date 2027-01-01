"""SLO 告警 + 语音交互流水线（差距 v7 G10 / G12）。"""

from __future__ import annotations

import unittest

from emb_apps.slo import SloTargets, SloTracker
from emb_apps.voice import TextEngine, VoiceAssistant, match_option


class Clock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class SloTest(unittest.TestCase):
    def test_success_rate_alert_once_then_recover(self) -> None:
        s = SloTracker(SloTargets(success_rate=0.8, window=10, min_tasks=5), clock=Clock())
        for ok in (True, True, False, False, True):
            s.task_finished(ok)
        alerts = s.check()
        self.assertEqual([a["slo"] for a in alerts], ["success_rate"])
        self.assertEqual(s.check(), [])  # 持续越线不重复报
        for _ in range(10):
            s.task_finished(True)
        self.assertEqual(s.check(), [])  # 恢复
        for _ in range(4):
            s.task_finished(False)
        self.assertEqual([a["slo"] for a in s.check()], ["success_rate"])  # 再次越线再报

    def test_interventions_and_mtbf(self) -> None:
        clk = Clock(0.0)
        s = SloTracker(SloTargets(interventions_per_100=10, mtbf_h=4, min_tasks=5), clock=clk)
        for _ in range(10):
            s.task_finished(True)
        s.intervention()
        s.intervention()
        clk.t = 2 * 3600.0
        s.fault()
        s.fault()
        snap = s.snapshot()
        self.assertEqual((snap["interventions_per_100"], snap["mtbf_h"]), (20.0, 1.0))
        self.assertEqual(sorted(a["slo"] for a in s.check()), ["interventions", "mtbf"])


class VoiceTest(unittest.TestCase):
    def make(self) -> tuple[VoiceAssistant, TextEngine, dict[str, list[str]], Clock]:
        calls: dict[str, list[str]] = {"submit": [], "answer": [], "estop": []}
        tts = TextEngine()
        clk = Clock()

        def submit(t: str) -> None:
            if "唱歌" in t:
                raise ValueError("没听懂")
            calls["submit"].append(t)

        va = VoiceAssistant(
            submit,
            lambda v: calls["answer"].append(v),
            lambda r: calls["estop"].append(r),
            tts,
            clock=clk,
        )
        return va, tts, calls, clk

    def test_wake_word_and_listen_window(self) -> None:
        va, tts, calls, clk = self.make()
        self.assertEqual(va.on_utterance("把杯子放到柜台上"), "ignored")  # 没唤醒（电视里的声音）
        self.assertEqual(va.on_utterance("小机，把杯子放到柜台上"), "submitted")
        self.assertEqual(calls["submit"], ["把杯子放到柜台上"])
        clk.t = 3.0
        self.assertEqual(va.on_utterance("再把方块放进碗里"), "submitted")  # 唤醒后窗口内免唤醒
        clk.t = 30.0
        self.assertEqual(va.on_utterance("回家"), "ignored")
        self.assertEqual(va.on_utterance("小机"), "ignored")
        self.assertEqual(tts.spoken[-1], "我在")
        self.assertTrue(va.on_utterance("给我唱歌").startswith("unmatched"))
        self.assertIn("没听懂", tts.spoken[-1])

    def test_safety_word_without_wake(self) -> None:
        va, tts, calls, _ = self.make()
        self.assertEqual(va.on_utterance("停！"), "estop")
        self.assertEqual(calls["estop"], ["voice_stop"])
        self.assertEqual(tts.spoken[-1], "已停止")

    def test_answer_question_by_ordinal_or_keyword(self) -> None:
        va, tts, calls, _ = self.make()
        opts = [
            {"label": "中等的红色东西（table上）", "value": "obj_1"},
            {"label": "小的红色方块（table上）", "value": "obj_4"},
        ]
        va.on_question("有好几个符合的，你说的是哪一个？", opts)
        self.assertIn("第2个", tts.spoken[-1])
        self.assertEqual(va.on_utterance("第二个"), "answered")
        self.assertEqual(calls["answer"], ["obj_4"])
        va.on_question("哪一个？", opts)
        self.assertEqual(va.on_utterance("中等的那个"), "answered")
        self.assertEqual(calls["answer"][-1], "obj_1")
        self.assertIsNone(match_option("第五个", opts))
        self.assertEqual(match_option("2", opts)["value"], "obj_4")

    def test_result_phrasing(self) -> None:
        va, tts, _, _ = self.make()
        va.on_result(False, explanation={"title": "没抓住", "advice": "把物体挪到桌面中间"})
        self.assertEqual(tts.spoken[-1], "没做成：没抓住。把物体挪到桌面中间")
        va.on_result(True, "杯子放到柜台上了")
        self.assertEqual(tts.spoken[-1], "好了，杯子放到柜台上了")


if __name__ == "__main__":
    unittest.main()
