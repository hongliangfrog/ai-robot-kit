"""迭代 v19：评测脚本的基线清单比较（只测函数，不启动仿真）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

M = [{"name": "ssm", "enabled": True, "source": "默认", "detail": ""}]


class EvalBaselineTest(unittest.TestCase):
    def test_missing_write_and_compare(self) -> None:
        from eval_humanoid import _compare_baseline

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "b" / "m.json"
            self.assertEqual(_compare_baseline(M, p, write=False), "")  # 没有基线：跳过
            self.assertEqual(_compare_baseline(M, p, write=True), "")
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), M)
            self.assertIn("一致", _compare_baseline(M, p, write=False))
            changed = [{**M[0], "enabled": False}]
            self.assertIn("on → **off**", _compare_baseline(changed, p, write=False))


if __name__ == "__main__":
    unittest.main()
