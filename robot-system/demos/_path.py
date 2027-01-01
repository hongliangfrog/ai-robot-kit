"""演示脚本共用：把 packages/*/src 加入 sys.path（未执行 make setup 时也能运行），返回仓库根目录。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

CONFIGS = ROOT / "configs"
OUT = ROOT / "outputs" / "demos"
OUT.mkdir(parents=True, exist_ok=True)
