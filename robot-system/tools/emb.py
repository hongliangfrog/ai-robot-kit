#!/usr/bin/env python3
"""未执行 `make setup` 时运行 `emb` 命令行：把 packages/*/src 加入 sys.path 后调用 emb_apps.cli。

用法：python3 tools/emb.py eval --experiment sim_reach_scripted
安装后请直接使用 `uv run emb ...`。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

from emb_apps.cli import main

if __name__ == "__main__":
    sys.exit(main())
