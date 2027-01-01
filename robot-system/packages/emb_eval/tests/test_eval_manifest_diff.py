"""装配清单比较（第三轮 v4）。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

BASE = [
    {"name": "ssm", "enabled": True, "source": "默认", "detail": ""},
    {"name": "local_planner", "enabled": False, "source": "默认", "detail": "纯追踪"},
    {"name": "telemetry", "enabled": True, "source": "选项", "detail": "outputs/a.jsonl"},
]


class ManifestDiffTest(unittest.TestCase):
    def test_identical_is_empty(self) -> None:
        from emb_eval.manifest_diff import compare

        d = compare(BASE, [dict(e) for e in BASE])
        self.assertTrue(d.empty)
        self.assertIn("一致", d.render_markdown())

    def test_toggle_change_add_remove(self) -> None:
        from emb_eval.manifest_diff import compare

        new = [
            {"name": "ssm", "enabled": False, "source": "nav.ssm", "detail": ""},
            {
                "name": "local_planner",
                "enabled": True,
                "source": "nav.local_planner",
                "detail": "mppi",
            },
            {"name": "imu", "enabled": True, "source": "robot.imu", "detail": "SimImu"},
        ]
        d = compare(BASE, new)
        self.assertEqual(d.added, ["imu"])
        self.assertEqual(d.removed, ["telemetry"])
        self.assertIn(("ssm", True, False), d.toggled)
        self.assertIn(("local_planner", "detail", "纯追踪", "mppi"), d.changed)
        md = d.render_markdown()
        self.assertIn("on → **off**", md)
        self.assertIn("| imu | 新增 |", md)

    def test_telemetry_path_ignored(self) -> None:
        from emb_eval.manifest_diff import compare

        new = [dict(e) for e in BASE]
        new[2] = {**new[2], "detail": "outputs/b.jsonl"}
        self.assertTrue(compare(BASE, new).empty)

    def test_safety_regression(self) -> None:
        """迭代 v31：SSM 被关掉 → 安全回归；局部控制器换类型 → 普通差异。"""
        from emb_eval.manifest_diff import compare

        new = [dict(e) for e in BASE]
        new[1] = {**new[1], "enabled": True, "detail": "mppi"}
        self.assertEqual(compare(BASE, new).safety_regressions, [])
        new[0] = {**new[0], "enabled": False}
        d = compare(BASE, new)
        self.assertEqual(d.safety_regressions, ["ssm"])
        self.assertTrue(d.render_markdown().startswith("**安全回归"))
        self.assertEqual(compare(BASE, BASE[1:]).safety_regressions, ["ssm"])  # 移除也算

    def test_cli_exit_codes(self) -> None:
        from emb_eval.manifest_diff import main

        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            a.write_text(json.dumps(BASE), encoding="utf-8")
            b.write_text(json.dumps(BASE), encoding="utf-8")
            self.assertEqual(main([str(a), str(b)]), 0)
            b.write_text(json.dumps(BASE[:1]), encoding="utf-8")
            self.assertEqual(main([str(a), str(b)]), 2)
            b.write_text(json.dumps(BASE[1:]), encoding="utf-8")  # 去掉了 ssm：安全回归
            self.assertEqual(main([str(a), str(b)]), 3)


if __name__ == "__main__":
    unittest.main()
