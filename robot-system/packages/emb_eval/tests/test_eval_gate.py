"""发布门禁（数据闭环 F9）。"""

from __future__ import annotations

import unittest


class GateTest(unittest.TestCase):
    def test_pass_and_all_failure_reasons(self) -> None:
        from emb_eval.gate import evaluate

        ok = evaluate(
            (58, 60),
            0.9,
            {"pass_rate": 1.0, "results": {"s1": True}},
            {"s1": True},
            0,
            {"n": 100, "p95": 0.1},
        )
        self.assertTrue(ok.passed, ok.reasons)
        bad = evaluate(
            (40, 60),
            0.9,
            {"pass_rate": 0.9, "results": {"s1": False}},
            {"s1": True},
            1,
            {"n": 100, "p95": 0.5},
        )
        self.assertFalse(bad.passed)
        self.assertEqual(len(bad.reasons), 5)  # 成功率、场景通过率、场景回退、安全、影子分歧
        self.assertFalse(evaluate((5, 5)).passed)  # 证据不足


if __name__ == "__main__":
    unittest.main()
