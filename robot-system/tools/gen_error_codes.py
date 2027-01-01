#!/usr/bin/env python3
"""由 `emb_apps.explain` 生成错误码文档 `docs/guides/error-codes.md`（`--check` 检查是否最新，CI 用）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "guides" / "error-codes.md"
ACTIONS = {
    "retry": "重试",
    "reset": "复位",
    "relocalize": "重新定位",
    "cancel": "取消",
    "call_help": "请工程师",
}
SEVERITY = {
    "info": "信息",
    "warning": "警告（任务失败，机器人可继续用）",
    "critical": "严重（机器人停机，需要人处理）",
}


def render() -> str:
    sys.path.insert(0, str(ROOT / "packages" / "emb_apps" / "src"))
    from emb_apps.explain import catalog

    lines = [
        "# 错误码表",
        "",
        "由 `tools/gen_error_codes.py` 从 `emb_apps/explain.py` 生成，**不要手改**。",
        "控制台、`/status` 的 `fault_explanation`、失败任务的 `explanation` 都使用这张表；`GET /errors` 返回同样内容。",
        "",
        "| 码 | 级别 | 用户看到 | 建议动作 | 控制台按钮 |",
        "|---|---|---|---|---|",
    ]
    for c in catalog():
        acts = "、".join(ACTIONS.get(str(a), str(a)) for a in c["actions"]) or "—"  # type: ignore[union-attr]
        lines.append(
            f"| {c['code']} | {SEVERITY[str(c['severity'])]} | {c['title']} | {c['advice'] or '—'} | {acts} |"
        )
    lines += [
        "",
        "新增失败原因：在 `explain.py` 加一条规则 → 在 `test_apps_explain.py` 的 `KNOWN` 加一条样例 → "
        "运行 `python tools/gen_error_codes.py` 更新本文件。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="只检查文档是否最新")
    a = p.parse_args(argv)
    text = render()
    if a.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print(
                f"{OUT.relative_to(ROOT)} 不是最新：运行 python tools/gen_error_codes.py",
                file=sys.stderr,
            )
            return 1
        print("错误码文档一致")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"已写入 {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
