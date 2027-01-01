"""迭代 v43：发布检查（只测纯函数与只读项，不跑子进程）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


class ReleaseCheckTest(unittest.TestCase):
    def test_versions_consistent_in_repo(self) -> None:
        from release_check import check_versions

        ok, detail = check_versions()
        self.assertTrue(ok, detail)

    def test_drill_and_eval_parsing(self) -> None:
        from release_check import check_drill, check_eval

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ok, detail = check_eval(d / "none")
            self.assertFalse(ok)
            self.assertIn("没有评测结果", detail)
            (d / "eval").mkdir()
            (d / "eval" / "summary.json").write_text(
                json.dumps(
                    {
                        "overall": {"successes": 17, "trials": 20, "ci95": [0.64, 0.95]},
                        "rounds_with_drift": 0,
                        "manifest_diff": "装配清单与基线不同",
                        "assembly_fingerprint": "abc",
                    }
                ),
                encoding="utf-8",
            )
            ok, detail = check_eval(d / "eval", min_lower=0.6)
            self.assertTrue(ok, detail)
            ok, detail = check_eval(d / "eval", min_lower=0.7)
            self.assertFalse(ok)
            (d / "drill").mkdir()
            (d / "drill" / "drill.json").write_text(
                json.dumps(
                    {
                        "ran": 4,
                        "passed": 3,
                        "rows": [
                            {
                                "scenario": "lidar_dropout",
                                "stopped": False,
                                "explained": True,
                                "recovered": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ok, detail = check_drill(d / "drill")
            self.assertFalse(ok)
            self.assertIn("lidar_dropout", detail)

    def test_report_render(self) -> None:
        from release_check import Item, render

        md = render([Item("A", True, "好"), Item("B", False, "坏", "修它")], "1.2.0")
        self.assertIn("| A | ✓ | 好 |", md)
        self.assertIn("不能发布：1 项未通过", md)


if __name__ == "__main__":
    unittest.main()
