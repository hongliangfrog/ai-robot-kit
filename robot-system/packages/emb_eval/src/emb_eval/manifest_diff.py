"""装配清单比较（集成待办第三轮 v4）：夜间评测与基线的 `manifest.json` 逐项对比。

成功率不变不代表系统没变：有人把默认配置里的 SSM 关了、或者局部控制器从 rpp 换成 mppi，
评测可能照样通过，但上线的已经不是验证过的那台机器人。这里把差异列出来，由人确认。

    python -m emb_eval.manifest_diff base/manifest.json new/manifest.json
    # 退出码：0 一致；2 有差异（提示）；3 有安全回归（安全组件被关闭 / 移除，迭代 v31）

清单格式：`emb_apps.assembly.Assembly.manifest()` 的输出，`[{name, enabled, source, detail}, ...]`。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 迭代 v31：安全相关组件——从 on 变 off 或被移除 = 安全回归（CLI 退出码 3，夜间 CI 失败）
SAFETY_COMPONENTS = frozenset(
    {
        "safety_supervisor",
        "collision_monitor",
        "ssm",
        "nav_quality.localization_guard",
        "fused_localizer",
        "velocity_smoother",
        "awareness.people",
    }
)


@dataclass
class ManifestDiff:
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    toggled: list[tuple[str, bool, bool]] = field(default_factory=list)  # (名字, 旧, 新)
    changed: list[tuple[str, str, str, str]] = field(default_factory=list)  # (名字, 字段, 旧, 新)

    @property
    def empty(self) -> bool:
        return not (self.added or self.removed or self.toggled or self.changed)

    @property
    def safety_regressions(self) -> list[str]:
        """安全组件从 on → off，或被移除。"""
        out = [n for n, a, b in self.toggled if n in SAFETY_COMPONENTS and a and not b]
        out += [n for n in self.removed if n in SAFETY_COMPONENTS]
        return sorted(out)

    def render_markdown(self) -> str:
        if self.empty:
            return "装配清单与基线一致。"
        lines = []
        if self.safety_regressions:
            lines += [
                "**安全回归：以下安全组件被关闭或移除："
                + "、".join(self.safety_regressions)
                + "**",
                "",
            ]
        lines += ["装配清单与基线不同（请确认是有意修改）：", "", "| 组件 | 变化 |", "|---|---|"]
        for n in self.added:
            lines.append(f"| {n} | 新增 |")
        for n in self.removed:
            lines.append(f"| {n} | 移除 |")
        for n, a, b in self.toggled:
            lines.append(f"| {n} | {'on' if a else 'off'} → **{'on' if b else 'off'}** |")
        for n, k, old, new in self.changed:
            lines.append(f"| {n} | {k}：{old or '（空）'} → {new or '（空）'} |")
        return "\n".join(lines)


def _index(m: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {str(e["name"]): e for e in m}


def compare(
    base: Sequence[Mapping[str, Any]],
    new: Sequence[Mapping[str, Any]],
    ignore_detail: Sequence[str] = ("telemetry",),
) -> ManifestDiff:
    """逐项比较。`detail` 中含路径 / 时间戳的组件（默认 telemetry）只比开关与来源。"""
    a, b = _index(base), _index(new)
    d = ManifestDiff(added=sorted(set(b) - set(a)), removed=sorted(set(a) - set(b)))
    for n in sorted(set(a) & set(b)):
        ea, eb = a[n], b[n]
        if bool(ea.get("enabled")) != bool(eb.get("enabled")):
            d.toggled.append((n, bool(ea.get("enabled")), bool(eb.get("enabled"))))
        keys = ("source",) if n in ignore_detail else ("source", "detail")
        for k in keys:
            if str(ea.get(k, "")) != str(eb.get(k, "")):
                d.changed.append((n, k, str(ea.get(k, "")), str(eb.get(k, ""))))
    return d


def load(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} 不是装配清单（应为列表）")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="装配清单与基线比较")
    ap.add_argument("base")
    ap.add_argument("new")
    a = ap.parse_args(argv)
    d = compare(load(a.base), load(a.new))
    print(d.render_markdown())
    if d.safety_regressions:
        return 3
    return 0 if d.empty else 2


if __name__ == "__main__":
    sys.exit(main())
