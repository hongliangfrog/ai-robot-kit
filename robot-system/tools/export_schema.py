#!/usr/bin/env python3
"""导出导航配置的 JSON Schema（迭代 v34），给编辑器做补全与实时校验。

    python tools/export_schema.py --out configs/nav/nav.schema.json
    python tools/export_schema.py --check          # CI：已提交的 schema 与代码一致

VS Code：在 `.vscode/settings.json` 里加
    "yaml.schemas": {"./configs/nav/nav.schema.json": "configs/nav/*.yaml"}
（需要 Red Hat YAML 插件），编辑导航配置时拼错键名即时标红。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "emb_core" / "src"))

OUT = ROOT / "configs" / "nav" / "nav.schema.json"


def render() -> str:
    from emb_core.schema import NAV, NAV_SCHEMA_VERSION, to_json_schema

    doc = to_json_schema(NAV)
    # 继承链里的子配置只写差异：编辑器里不强制 required（完整性由 check_nav 在装配时检查）
    doc.pop("required", None)
    doc["properties"]["extends"] = {
        "type": "string",
        "description": "继承的导航配置名（configs/nav/<名>.yaml）",
    }
    doc = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"导航配置（schema_version {NAV_SCHEMA_VERSION}）",
        **doc,
    }
    return json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text, out = render(), Path(a.out)
    if a.check:
        if not out.is_file() or out.read_text(encoding="utf-8") != text:
            print(f"{out} 不是最新：运行 python tools/export_schema.py", file=sys.stderr)
            return 1
        print("导航配置 JSON Schema 一致")
        return 0
    out.write_text(text, encoding="utf-8")
    print(f"已写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
