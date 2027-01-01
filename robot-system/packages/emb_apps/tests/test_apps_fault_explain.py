"""故障演练的"说得清"（第三轮 v3）：注入场景后常见的失败原因都映射到非兜底错误码（不是 E-SYS-999）。"""

from __future__ import annotations

import unittest


class FaultExplainTest(unittest.TestCase):
    def test_fault_reasons_are_explained(self) -> None:
        from emb_apps.explain import explain

        cases = {
            "localization_lost": "E-LOC-003",
            "HardwareError: [注入] 激光数据过期": "E-DEV-002",
            "collision_monitor:stale": "E-DEV-002",
            "HardwareError: MuJoCo 底盘 base 故障锁存：[注入] 底盘断连（人工复位 reset_fault）": "E-DEV-003",
        }
        for reason, code in cases.items():
            with self.subTest(reason):
                self.assertEqual(explain(reason).code, code)


if __name__ == "__main__":
    unittest.main()
