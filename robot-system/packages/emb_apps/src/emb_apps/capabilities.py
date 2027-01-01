"""能力目录（迭代 v65 ~ v67）：`configs/product/capabilities.yaml` + 装配清单 → 每项能力当前是否可用。

    cat = load_catalog(root)
    av = available(cat, asm.manifest())      # [{id, title, available, missing, status, limits}]

控制台据此只展示可用的能力；不可用的给出原因（缺哪个组件），而不是让用户说了之后才失败。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from emb_core.errors import ConfigError

STATUSES = ("sim_eval", "unit", "none", "real")


def load_catalog(config_root: Path) -> list[dict[str, Any]]:
    from emb_core.config import load_yaml

    p = Path(config_root) / "product" / "capabilities.yaml"
    d = load_yaml(p)
    caps = list(d.get("capabilities") or [])
    ids = [str(c.get("id")) for c in caps]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{p}：能力 id 重复")
    for c in caps:
        if c.get("status") not in STATUSES:
            raise ConfigError(f"{p}：{c.get('id')} 的 status 应为 {STATUSES}")
        if not isinstance(c.get("requires", []), list):
            raise ConfigError(f"{p}：{c.get('id')} 的 requires 应为列表")
        if not isinstance(c.get("frozen", False), bool):
            raise ConfigError(f"{p}：{c.get('id')} 的 frozen 应为 true / false")
    return caps


def available(
    catalog: Sequence[Mapping[str, Any]], manifest: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """按装配清单判断每项能力是否可用：`requires` 里的组件全部 enabled。

    `frozen: true`（docs/product/frozen.md）的能力照常报告可用性，但带 `frozen` 标记：
    控制台与对外材料不宣称冻结能力，即使显式开启了相关组件。
    """
    on = {str(e["name"]) for e in manifest if e.get("enabled")}
    out = []
    for c in catalog:
        req = [str(r) for r in c.get("requires", [])]
        missing = [r for r in req if r not in on]
        out.append(
            {
                "id": c["id"],
                "title": c.get("title", ""),
                "available": not missing,
                "missing": missing,
                "status": c.get("status"),
                "frozen": bool(c.get("frozen", False)),
                "limits": list(c.get("limits") or []),
            }
        )
    return out
