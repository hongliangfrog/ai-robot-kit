"""策略注册表：离线门禁、灰度分流、线上回滚 / 全量（差距 §2 学习与数据）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from emb_policies.policy_registry import GateConfig, PolicyRegistry, PolicyVersion, wilson_lower


class RegistryTest(unittest.TestCase):
    def make(self, d: str) -> PolicyRegistry:
        r = PolicyRegistry(
            Path(d) / "reg.json",
            GateConfig(
                min_offline_trials=20,
                canary_fraction=0.2,
                min_online_trials=30,
                regression_margin=0.05,
            ),
        )
        base = r.register(PolicyVersion("pick", "v1", "/m/v1"), bootstrap=True)
        base.offline_success = 0.8
        return r

    def test_offline_gate(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            r = self.make(d)
            r.register(PolicyVersion("pick", "v2", "/m/v2"))
            self.assertFalse(r.offline_gate("pick", "v2", 10, 10, 0))  # 试验太少
            r.versions["pick"]["v2"].stage = "registered"
            self.assertFalse(r.offline_gate("pick", "v2", 29, 30, 1))  # 有安全事件
            r.register(PolicyVersion("pick", "v3", "/m/v3"))
            self.assertTrue(r.offline_gate("pick", "v3", 28, 30, 0))
            self.assertEqual(r.canary("pick").version, "v3")
            with self.assertRaises(ValueError):
                r.register(PolicyVersion("pick", "v3", "/m/v3"))

    def test_canary_split_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            r = self.make(d)
            r.register(PolicyVersion("pick", "v2", "/m/v2"))
            r.offline_gate("pick", "v2", 28, 30, 0)
            picks = [r.choose("pick", f"task{i}").version for i in range(1000)]
            share = picks.count("v2") / len(picks)
            self.assertAlmostEqual(share, 0.2, delta=0.05)
            self.assertEqual(r.choose("pick", "task7").version, r.choose("pick", "task7").version)

    def test_rollback_and_promote(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            r = self.make(d)
            r.register(PolicyVersion("pick", "bad", "/m/bad"))
            r.offline_gate("pick", "bad", 28, 30, 0)
            for i in range(30):
                stage = r.report("pick", "bad", ok=i % 2 == 0)  # 线上只有 50%
            self.assertEqual(stage, "rolled_back")
            self.assertEqual(r.stable("pick").version, "v1")
            r.register(PolicyVersion("pick", "good", "/m/good"))
            r.offline_gate("pick", "good", 28, 30, 0)
            for i in range(30):
                stage = r.report("pick", "good", ok=i % 10 != 0)  # 90%
            self.assertEqual(stage, "stable")
            self.assertEqual(r.stable("pick").version, "good")
            self.assertEqual(r.versions["pick"]["v1"].stage, "retired")
            # 持久化后状态一致
            r2 = PolicyRegistry(Path(d) / "reg.json")
            self.assertEqual(r2.stable("pick").version, "good")

    def test_wilson(self) -> None:
        self.assertEqual(wilson_lower(0, 0), 0.0)
        self.assertAlmostEqual(wilson_lower(30, 30), 0.886, places=2)


if __name__ == "__main__":
    unittest.main()
