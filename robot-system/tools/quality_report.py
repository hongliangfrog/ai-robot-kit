#!/usr/bin/env python3
"""质量报告（迭代 v75）：需求追溯矩阵 + 风险登记 → `docs/quality/traceability.md`。只读 YAML，秒级。

python tools/quality_report.py            # 生成
python tools/quality_report.py --check    # CI：已提交的报告与 YAML 一致
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "docs" / "quality"
OUT = Q / "traceability.md"
LEVEL = {"unit": "单元 / 替身", "sim": "仿真整机", "hil": "真机（待执行）"}


def render() -> str:
    reqs = yaml.safe_load((Q / "requirements.yaml").read_text(encoding="utf-8"))["requirements"]
    risks = yaml.safe_load((Q / "risks.yaml").read_text(encoding="utf-8"))["risks"]
    lines = [
        "# 需求追溯与风险（生成文件，不要手改）",
        "",
        "由 `tools/quality_report.py` 从 `docs/quality/requirements.yaml`、`risks.yaml` 生成；"
        "引用完整性由 `tests/tools/test_tools_traceability.py` 检查。",
        "",
        "**注意：没有任何一条需求达到真机验证级别**（仓库尚未上过真机）。",
        "",
        "## 需求",
        "",
        "| 需求 | 内容 | 验证级别 | 证据 |",
        "|---|---|---|---|",
    ]
    for r in reqs:
        ev = "<br>".join(f"`{p}`" for p in r["verify"])
        lines.append(f"| {r['id']} | {r['text']} | {LEVEL[r['level']]} | {ev} |")
    counts: dict[str, int] = {}
    for r in reqs:
        counts[r["level"]] = counts.get(r["level"], 0) + 1
    lines += [
        "",
        "验证级别统计：" + "，".join(f"{LEVEL[k]} {v} 条" for k, v in sorted(counts.items())),
        "",
        "## 风险",
        "",
        "| 风险 | 危害 | 严重度 × 可能性 | 缓解 | 残余风险 |",
        "|---|---|---|---|---|",
    ]
    for k in sorted(risks, key=lambda x: -x["severity"] * x["likelihood"]):
        lines.append(
            f"| {k['id']} | {k['hazard']} | {k['severity']} × {k['likelihood']} = {k['severity'] * k['likelihood']} "
            f"| {', '.join(k['mitigations'])} | {k.get('residual') or '—'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text = render()
    if a.check:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            print(
                f"{OUT.relative_to(ROOT)} 不是最新：运行 python tools/quality_report.py",
                file=sys.stderr,
            )
            return 1
        print("质量报告一致")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"已写入 {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
