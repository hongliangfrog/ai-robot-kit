"""迭代 v11：配置展开与差异。"""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class ConfigDiffTest(unittest.TestCase):
    def test_flatten(self) -> None:
        from emb_core.config import flatten

        self.assertEqual(
            flatten({"a": {"b": 1, "c": {"d": [1, 2]}}, "e": {}}),
            {"a.b": 1, "a.c.d": [1, 2], "e": {}},
        )

    def test_diff(self) -> None:
        from emb_core.config import diff_configs

        d = diff_configs({"a": {"b": 1, "c": 2}, "x": 1}, {"a": {"b": 1, "c": 3, "n": True}})
        self.assertEqual(d["added"], [("a.n", None, True)])
        self.assertEqual(d["removed"], [("x", 1, None)])
        self.assertEqual(d["changed"], [("a.c", 2, 3)])

    def test_provenance(self) -> None:
        """迭代 v38：每个配置项的来源文件；结果与 load_nav 相同。"""
        from emb_core.config import load_nav, load_nav_with_provenance, nav_chain

        root = ROOT / "configs"
        cfg, src = load_nav_with_provenance(root, "home_real_full")
        self.assertEqual(cfg, load_nav(root, "home_real_full"))
        self.assertEqual(
            [n for n, _ in nav_chain(root, "home_real_full")],
            ["home_real", "home_real_bringup", "home_real_nav", "home_real_full"],
        )
        self.assertEqual(src["manipulation.arm_timing"], "home_real_full")
        self.assertEqual(src["collision_monitor.min_valid_ratio"], "home_real_bringup")
        self.assertEqual(src["local_planner.type"], "home_real_nav")
        self.assertEqual(src["places.home.x_m"], "home_real")

    def test_real_chain_each_step_is_small(self) -> None:
        """上机分档的前提：每档只新增少数变量（≤ 15 个叶子项；bringup 档要一次性写全安全链，约 13 项）。"""
        from emb_core.config import diff_configs, load_nav

        root = ROOT / "configs"
        chain = ["home_real", "home_real_bringup", "home_real_nav", "home_real_full"]
        cfgs = [load_nav(root, n) for n in chain]
        for a, b, n in zip(cfgs, cfgs[1:], chain[1:]):
            d = diff_configs(a, b)
            total = sum(len(v) for v in d.values())
            with self.subTest(n):
                self.assertGreater(total, 0)
                self.assertLessEqual(total, 15, d)


if __name__ == "__main__":
    unittest.main()
