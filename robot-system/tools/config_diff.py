#!/usr/bin/env python3
"""导航配置差异（迭代 v11）：展开 `extends` 后逐项比较，输出 Markdown 表。

    python tools/config_diff.py home_real_bringup home_real_nav
    python tools/config_diff.py --chain home_real,home_real_bringup,home_real_nav,home_real_full
    python tools/config_diff.py --nav home_real_full --explain collision_monitor   # 迭代 v38：值从哪个文件来

上机分档时用：每一档比上一档到底多开了什么，一眼看清。只读配置，不连接设备。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

from emb_core.config import diff_configs, load_nav

LABEL = {"added": "新增", "removed": "删除", "changed": "修改"}


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    return s if len(s) <= 60 else s[:57] + "…"


def render(a_name: str, b_name: str, configs: Path) -> str:
    d = diff_configs(load_nav(configs, a_name), load_nav(configs, b_name))
    rows = [(LABEL[k], p, o, n) for k in ("added", "changed", "removed") for p, o, n in d[k]]
    lines = [f"### {a_name} → {b_name}（{len(rows)} 项）", ""]
    if not rows:
        return "\n".join([*lines, "无差异。", ""])
    lines += ["| 变化 | 配置项 | 原值 | 新值 |", "|---|---|---|---|"]
    lines += [f"| {k} | `{p}` | {_fmt(o)} | {_fmt(n)} |" for k, p, o, n in rows]
    return "\n".join([*lines, ""])


def explain_key(nav: str, key: str, configs: Path) -> str:
    """迭代 v38：某个配置项的最终值、来源文件，以及继承链上每一层的写法。"""
    from emb_core.config import flatten, load_nav_with_provenance, nav_chain

    cfg, src = load_nav_with_provenance(configs, nav)
    flat = flatten(cfg)
    hits = sorted(k for k in flat if k == key or k.startswith(key + "."))
    if not hits:
        return f"{nav}：没有配置项 {key}（未写 = 用代码默认值）"
    lines = [f"### {nav} · {key}", "", "| 配置项 | 最终值 | 来自 |", "|---|---|---|"]
    lines += [f"| `{k}` | {_fmt(flat[k])} | {src[k]}.yaml |" for k in hits]
    lines += ["", "继承链上每一层的写法（后者覆盖前者）：", ""]
    for fname, data in nav_chain(configs, nav):
        f = flatten(data)
        own = {k: v for k, v in f.items() if k == key or k.startswith(key + ".")}
        lines.append(
            f"- {fname}.yaml："
            + ("，".join(f"`{k}` = {_fmt(v)}" for k, v in own.items()) or "（未写）")
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*", help="两份导航配置名（configs/nav/<名>.yaml）")
    ap.add_argument("--chain", default="", help="逗号分隔的配置链，逐档比较")
    ap.add_argument("--configs", default=str(ROOT / "configs"))
    ap.add_argument("--nav", default="", help="迭代 v38：配合 --explain，查看某份配置")
    ap.add_argument("--explain", default="", help="配置项（点分路径），打印最终值与来源文件")
    a = ap.parse_args(argv)
    configs = Path(a.configs)
    if a.explain:
        if not a.nav:
            ap.error("--explain 需要 --nav")
        print(explain_key(a.nav, a.explain, configs))
        return 0
    chain = [x for x in a.chain.split(",") if x] if a.chain else list(a.names)
    if len(chain) < 2:
        ap.error("需要至少两份配置（位置参数两个，或 --chain）")
    print("\n".join(render(x, y, configs) for x, y in zip(chain, chain[1:])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
