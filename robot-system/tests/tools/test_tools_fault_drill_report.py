"""迭代 v18：故障演练 Markdown 报告（只测渲染，不启动仿真）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


class DrillReportTest(unittest.TestCase):
    def test_render(self) -> None:
        from fault_drill import render_markdown

        md = render_markdown(
            {
                "ran": 2,
                "passed": 1,
                "rows": [
                    {
                        "scenario": "base_disconnect",
                        "expect": "停车",
                        "stopped": True,
                        "explained": True,
                        "code": "E-DEV-003",
                        "recovered": True,
                        "reason": "HardwareError: [注入] 底盘断连",
                    },
                    {
                        "scenario": "lidar_dropout",
                        "expect": "保守",
                        "stopped": False,
                        "explained": True,
                        "code": "OK-000",
                        "recovered": True,
                        "reason": "reached|x",
                    },
                    {"scenario": "supervisor_silent", "skipped": "eval profile 不启动心跳看门狗"},
                ],
                "manifest": [
                    {"name": "ssm", "enabled": True},
                    {"name": "local_planner", "enabled": False},
                ],
            },
            "humanoid_living_room",
        )
        self.assertIn("通过 1 / 2", md)
        self.assertIn("| base_disconnect | 停车 | ✓ | ✓ E-DEV-003 | ✓ |", md)
        self.assertIn("| lidar_dropout | 保守 | ✗ |", md)
        self.assertIn("reached/x", md)  # 竖线转义，不破坏表格
        self.assertIn("跳过：eval profile", md)
        self.assertIn("装配（开启的组件）：ssm", md)
        self.assertNotIn("local_planner", md.split("装配")[1])


if __name__ == "__main__":
    unittest.main()
