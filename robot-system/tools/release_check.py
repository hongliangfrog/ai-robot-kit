#!/usr/bin/env python3
"""发布检查（迭代 v43）：把发版前要确认的事项收在一处，输出一张 Markdown 表，全部通过才返回 0。

    python tools/release_check.py                       # 只读检查（秒级）：版本、生成文件、分层、配置、证据文件
    python tools/release_check.py --run-fast            # 另外执行快速测试与 lint（约 5 分钟）
    python tools/release_check.py --eval outputs/eval_release --drill outputs/fault_drill --soak outputs/soak

证据（整机评测、故障演练、长稳）只**读取**已有输出，不在这里跑——它们是分钟到小时级，
应当按 `docs/history/iterations/v59-v64-sensors.md` 的顺序单独执行，结果目录传给这里。

检查项：
1. 版本号：根目录与各包一致；
2. 生成文件最新：错误码文档、导航配置 JSON Schema；
3. 分层依赖规则；
4. 真机分档配置能通过 schema；
5. （`--run-fast`）快速测试、ruff；
6. 整机评测：总体 Wilson 下限 ≥ `--min-eval-lower`，无挂载漂移，装配清单与基线无安全回归；
7. 故障演练：全部通过（跳过项不计）；
8. 长稳：`gate_passed`。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))


@dataclass
class Item:
    name: str
    ok: bool
    detail: str
    fix: str = ""


def _version_of(p: Path) -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', p.read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else ""


def check_versions() -> tuple[bool, str]:
    root = _version_of(ROOT / "pyproject.toml")
    bad = [
        p.parent.name
        for p in sorted((ROOT / "packages").glob("*/pyproject.toml"))
        if _version_of(p) and _version_of(p) != root
    ]
    return (not bad, f"{root}" if not bad else f"根 {root}，不一致：{', '.join(bad)}")


def _py(*args: str) -> tuple[bool, str]:
    r = subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
    return r.returncode == 0, tail[0][:120]


def check_real_configs() -> tuple[bool, str]:
    from emb_core.config import load_nav
    from emb_core.schema import check_nav

    names = [p.stem for p in sorted((ROOT / "configs" / "nav").glob("home_real*.yaml"))]
    errs = []
    for n in names:
        try:
            check_nav(load_nav(ROOT / "configs", n), n)
        except Exception as exc:
            errs.append(f"{n}: {str(exc).splitlines()[0]}")
    return (not errs, f"{len(names)} 份通过" if not errs else "；".join(errs))


def check_eval(d: Path, min_lower: float = 0.7) -> tuple[bool, str]:
    p = d / "summary.json"
    if not p.is_file():
        return False, f"没有评测结果 {p}"
    s = json.loads(p.read_text(encoding="utf-8"))
    o = s.get("overall", {})
    lo = float((o.get("ci95") or [0.0, 0.0])[0])
    problems = []
    if lo < min_lower:
        problems.append(f"Wilson 下限 {lo:.2f} < {min_lower}")
    if s.get("rounds_with_drift"):
        problems.append(f"{s['rounds_with_drift']} 回合挂载漂移")
    if "安全回归" in str(s.get("manifest_diff", "")):
        problems.append("装配清单有安全回归")
    detail = f"{o.get('successes')}/{o.get('trials')}，下限 {lo:.2f}，指纹 {s.get('assembly_fingerprint', '?')}"
    return (not problems, detail + ("；" + "；".join(problems) if problems else ""))


def check_drill(d: Path) -> tuple[bool, str]:
    p = d / "drill.json"
    if not p.is_file():
        return False, f"没有故障演练结果 {p}"
    s = json.loads(p.read_text(encoding="utf-8"))
    bad = [
        r["scenario"]
        for r in s.get("rows", [])
        if not r.get("skipped")
        and not (r.get("stopped") and r.get("explained") and r.get("recovered"))
    ]
    return (
        not bad,
        f"{s.get('passed')}/{s.get('ran')}" + (f"；未通过：{', '.join(bad)}" if bad else ""),
    )


def check_soak(d: Path) -> tuple[bool, str]:
    p = d / "summary.json"
    if not p.is_file():
        return False, f"没有长稳结果 {p}"
    s = json.loads(p.read_text(encoding="utf-8"))
    return (
        bool(s.get("gate_passed")),
        f"{s.get('rounds')} 轮，成功率 {s.get('success_rate')}，"
        f"崩溃 {s.get('crashes')}，场景门禁失败 {s.get('gate', {}).get('failed_scenarios')}",
    )


def render(items: list[Item], version: str) -> str:
    lines = [f"# 发布检查（{version}）", "", "| 项 | 结果 | 说明 |", "|---|---|---|"]
    lines += [
        f"| {i.name} | {'✓' if i.ok else '✗'} | {i.detail}{('（' + i.fix + '）') if i.fix and not i.ok else ''} |"
        for i in items
    ]
    n_bad = sum(not i.ok for i in items)
    lines += ["", "可以发布" if not n_bad else f"不能发布：{n_bad} 项未通过", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-fast", action="store_true", help="执行快速测试与 lint（约 5 分钟）")
    ap.add_argument("--eval", default="", help="整机评测输出目录（eval_humanoid --out）")
    ap.add_argument("--drill", default="", help="故障演练输出目录")
    ap.add_argument("--soak", default="", help="长稳输出目录")
    ap.add_argument("--min-eval-lower", type=float, default=0.7)
    ap.add_argument("--out", default="", help="报告写到这个文件（Markdown）")
    a = ap.parse_args(argv)
    items: list[Item] = []
    ok, d = check_versions()
    items.append(Item("版本号一致", ok, d, "改齐各包 pyproject.toml 的 version"))
    ok, d = _py("tools/gen_error_codes.py", "--check")
    items.append(Item("错误码文档最新", ok, d, "python tools/gen_error_codes.py"))
    ok, d = _py("tools/export_schema.py", "--check")
    items.append(Item("导航配置 JSON Schema 最新", ok, d, "python tools/export_schema.py"))
    ok, d = _py("tools/check_layers.py")
    items.append(Item("分层依赖规则", ok, d))
    ok, d = check_real_configs()
    items.append(Item("真机分档配置通过 schema", ok, d))
    if a.run_fast:
        ok, d = _py("-m", "pytest", "-q", "-m", "not sim and not hil and not gpu")
        items.append(Item("快速测试", ok, d))
        ok, d = _py("-m", "ruff", "check", ".")
        items.append(Item("ruff", ok, d))
    if a.eval:
        ok, d = check_eval(Path(a.eval), a.min_eval_lower)
        items.append(Item("整机评测", ok, d, "make eval-release"))
    else:
        items.append(
            Item(
                "整机评测",
                False,
                "未提供结果目录",
                "先运行 make eval-release，再传 --eval outputs/eval_release",
            )
        )
    if a.drill:
        ok, d = check_drill(Path(a.drill))
        items.append(Item("故障演练", ok, d, "make fault-drill"))
    else:
        items.append(
            Item(
                "故障演练",
                False,
                "未提供结果目录",
                "先运行 make fault-drill，再传 --drill outputs/fault_drill",
            )
        )
    if a.soak:
        ok, d = check_soak(Path(a.soak))
        items.append(Item("长稳", ok, d, "tools/soak_test.py --hours 8"))
    else:
        items.append(
            Item(
                "长稳",
                False,
                "未提供结果目录",
                "先运行 tools/soak_test.py --hours 8 --out outputs/soak，再传 --soak",
            )
        )
    from emb_apps.build_info import build_info

    text = render(items, str(build_info()["version"]))
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0 if all(i.ok for i in items) else 1


if __name__ == "__main__":
    sys.exit(main())
