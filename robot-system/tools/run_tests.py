#!/usr/bin/env python3
"""不依赖 pytest 的测试运行器。

把 packages/*/src 加入 sys.path，用 unittest 发现并运行：
- packages/*/tests/test_*.py
- tests/integration/test_*.py

测试文件名全局唯一（带包前缀），所以可以放进同一个模块命名空间。
安装开发工具后请改用 `make test`（pytest），两者运行同一批测试。

用法：python3 tools/run_tests.py [-k 关键字] [-v]
"""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def iter_test_dirs() -> list[Path]:
    dirs = sorted(p / "tests" for p in (ROOT / "packages").iterdir() if (p / "tests").is_dir())
    for sub in ("integration", "tools", "apps"):
        d = ROOT / "tests" / sub
        if d.is_dir():
            dirs.append(d)
    return dirs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行全部测试（unittest）")
    parser.add_argument("-k", dest="keyword", default=None, help="只运行名字包含该关键字的测试文件")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    for src in sorted((ROOT / "packages").glob("*/src")):
        sys.path.insert(0, str(src))

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for test_dir in iter_test_dirs():
        sys.path.insert(0, str(test_dir))
        for file in sorted(test_dir.glob("test_*.py")):
            if args.keyword and args.keyword not in file.stem:
                continue
            suite.addTests(loader.loadTestsFromName(file.stem))

    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
