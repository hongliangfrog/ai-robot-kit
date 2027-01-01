"""迭代 v16：预检的"真机推荐保护项"。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


class PreflightRecommendTest(unittest.TestCase):
    def _run(self, nav):  # type: ignore[no-untyped-def]
        import preflight

        r = preflight.Report()
        preflight.check_real_recommended(r, nav)
        (c,) = r.items
        return c

    def test_bringup_config_has_all(self) -> None:
        from emb_core.config import load_nav

        c = self._run(load_nav(ROOT / "configs", "home_real_bringup"))
        self.assertEqual(c.level, "ok", c.detail)

    def test_base_real_config_warns(self) -> None:
        """home_real（未分档）没有碰撞监控 / 平滑器：应警告而不是阻塞。"""
        from emb_core.config import load_nav

        c = self._run(load_nav(ROOT / "configs", "home_real"))
        self.assertEqual(c.level, "warn")
        self.assertIn("collision_monitor", c.detail)
        self.assertNotIn("localization.output", c.detail)  # home_real 已设 guarded

    def test_strict_mode(self) -> None:
        """迭代 v25：严格模式下警告也阻塞；豁免项不阻塞并标注。"""
        import preflight

        r = preflight.Report()
        r.warn("IMU", "未配置")
        r.warn("颜色标定", "未标定")
        self.assertEqual(r.blocking, [])
        r.strict = True
        self.assertEqual(len(r.blocking), 2)
        r.allow = frozenset({"IMU"})
        self.assertEqual([c.name for c in r.blocking], ["颜色标定"])
        self.assertIn("IMU（已豁免）", r.render())
        self.assertIn("严格模式", r.render())

    def test_zero_ratio_counts_as_off(self) -> None:
        c = self._run(
            {
                "collision_monitor": {"min_valid_ratio": 0},
                "ssm": {"min_valid_ratio": 0.3},
                "velocity_smoother": {"max_accel": [1, 1, 1]},
                "localization": {"output": "guarded"},
            }
        )
        self.assertEqual(c.level, "warn")
        self.assertIn("collision_monitor.min_valid_ratio", c.detail)


if __name__ == "__main__":
    unittest.main()
