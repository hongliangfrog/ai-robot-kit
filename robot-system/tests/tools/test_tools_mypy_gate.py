"""mypy 门禁：解析错误条数；解析不到时报错而不是放行。"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

_P = Path(__file__).resolve().parents[2] / "tools" / "mypy_gate.py"
_spec = importlib.util.spec_from_file_location("mypy_gate", _P)
assert _spec is not None and _spec.loader is not None
gate = importlib.util.module_from_spec(_spec)
sys.modules["mypy_gate"] = gate
_spec.loader.exec_module(gate)


class MypyGateTest(unittest.TestCase):
    def test_count(self) -> None:
        self.assertEqual(
            gate.count_errors(
                "x.py:1: error: ...\nFound 186 errors in 66 files (checked 283 source files)"
            ),
            186,
        )
        self.assertEqual(gate.count_errors("Found 1 error in 1 file (checked 3 source files)"), 1)
        self.assertEqual(gate.count_errors("Success: no issues found in 283 source files"), 0)

    def test_unparseable_is_error(self) -> None:
        with self.assertRaises(ValueError):
            gate.count_errors("mypy: can't read file 'x'")


if __name__ == "__main__":
    unittest.main()
