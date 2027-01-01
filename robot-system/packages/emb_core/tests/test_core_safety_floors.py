"""迭代 v49：安全参数下限（合法但会让保护失效的配置）。"""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = {"map": {"pgm": "x"}, "places": {"home": {"x_m": 0.0, "y_m": 0.0}}}


class SafetyFloorTest(unittest.TestCase):
    def test_ok_configs(self) -> None:
        from emb_core.config import load_nav
        from emb_core.schema import safety_floor_checks

        for n in (
            "home_real_bringup",
            "home_real_nav",
            "home_real_full",
            "reference_full",
            "living_room",
        ):
            with self.subTest(n):
                self.assertEqual(safety_floor_checks(load_nav(ROOT / "configs", n)), [])

    def test_short_stop_zone(self) -> None:
        from emb_core.schema import safety_floor_checks

        e = safety_floor_checks(
            {
                **BASE,
                "collision_monitor": {
                    "polygons": [{"name": "stop", "action": "stop", "box": [0.0, 0.05, -0.3, 0.3]}]
                },
            }
        )
        self.assertEqual(len(e), 1)
        self.assertIn("stop 区域前向", e[0])

    def test_no_stop_zone(self) -> None:
        from emb_core.schema import safety_floor_checks

        e = safety_floor_checks(
            {
                **BASE,
                "collision_monitor": {
                    "polygons": [
                        {"name": "slow", "action": "slowdown", "box": [0.0, 0.9, -0.3, 0.3]}
                    ]
                },
            }
        )
        self.assertTrue(any("没有 stop 区域" in x for x in e))

    def test_ratio_and_decel_and_ssm(self) -> None:
        from emb_core.schema import safety_floor_checks

        e = safety_floor_checks(
            {
                **BASE,
                "collision_monitor": {
                    "min_valid_ratio": 0.95,
                    "polygons": [{"name": "stop", "action": "stop", "box": [0.0, 0.4, -0.3, 0.3]}],
                },
                "velocity_smoother": {"max_decel": [-0.1, -0.8, -2.0]},
                "ssm": {"a_stop": 8.0},
            }
        )
        self.assertEqual(len(e), 3, e)

    def test_check_nav_raises(self) -> None:
        from emb_core.errors import ConfigError
        from emb_core.schema import check_nav

        with self.assertRaises(ConfigError):
            check_nav({**BASE, "ssm": {"a_stop": 8.0}})


if __name__ == "__main__":
    unittest.main()
