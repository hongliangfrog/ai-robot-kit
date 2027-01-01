#!/usr/bin/env python3
"""mypy 门禁（工程打磨方案 S0-6）：存量错误不阻塞，**新增**错误阻塞。

    python tools/mypy_gate.py                 # 运行 mypy，错误数 > 基线 → 退出码 1
    python tools/mypy_gate.py --update        # 错误数减少后，把基线下调到当前值（只降不升）

基线存在 `tools/mypy_baseline.txt`（一个整数）。按条数比较而不是逐条比较：
存量错误的行号会随无关改动漂移，逐条比较噪声太大；条数只降不升足以阻止债务增长。

`ZERO_PACKAGES` 里的包已清零（learning-deploy-plan A2），出现任何一条错误都阻塞。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools" / "mypy_baseline.txt"
_SUMMARY = re.compile(r"Found (\d+) errors? in")
# 已清零的包：任何错误都阻塞（不走条数基线）
ZERO_PACKAGES = (
    "emb_core",
    "emb_safety",
    "emb_policies",
    "emb_inference",
    "emb_eval",
    "emb_skills",
)


def count_errors(output: str) -> int:
    """从 mypy 输出解析错误条数；`Success:` 视为 0。解析不到时报错（不能静默放行）。"""
    m = _SUMMARY.search(output)
    if m:
        return int(m.group(1))
    if "Success:" in output:
        return 0
    raise ValueError("无法从 mypy 输出解析错误条数：\n" + output[-2000:])


def zero_package_errors(output: str) -> list[str]:
    """`ZERO_PACKAGES` 中出现的错误行。"""
    prefixes = tuple(f"packages/{p}/" for p in ZERO_PACKAGES)
    return [ln for ln in output.splitlines() if ln.startswith(prefixes) and ": error: " in ln]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--update", action="store_true", help="错误数下降时下调基线")
    ap.add_argument(
        "--mypy", default=[sys.executable, "-m", "mypy"], nargs="+", help=argparse.SUPPRESS
    )
    a = ap.parse_args(argv)
    proc = subprocess.run(a.mypy, cwd=ROOT, capture_output=True, text=True, check=False)
    out = proc.stdout + proc.stderr
    n = count_errors(out)
    base = int(BASELINE.read_text().strip())
    print(f"mypy 错误 {n} 条（基线 {base}）")
    zero = zero_package_errors(out)
    if zero:
        print("\n".join(zero))
        print(f"::error::已清零的包（{', '.join(ZERO_PACKAGES)}）出现 {len(zero)} 条 mypy 错误。")
        return 1
    if n > base:
        print(out[-6000:])
        print(f"::error::mypy 新增 {n - base} 条错误。修掉新增的错误；不要上调基线。")
        return 1
    if n < base:
        if a.update:
            BASELINE.write_text(f"{n}\n")
            print(f"基线已下调：{base} → {n}")
        else:
            print(
                f"比基线少 {base - n} 条：运行 `python tools/mypy_gate.py --update` 下调基线并提交"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
