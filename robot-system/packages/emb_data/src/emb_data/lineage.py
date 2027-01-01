"""数据血缘（数据闭环 D8）：片段 → 数据集 → 模型 → 评测 → 部署，全程可追溯。

图存储为 JSONL 边表（追加写）：`{src, dst, kind, t, meta}`，节点 id 带类型前缀：
`clip:<digest>`、`dataset:<名@摘要>`、`model:<技能@版本>`、`eval:<id>`、`deploy:<机器人@时间>`。

能回答的问题：
- `upstream(node)`：这个模型用了哪些数据集、哪些片段（→ 哪些机器人、哪天）；
- `downstream(node)`：这个片段（例如用户要求删除的数据）进入了哪些数据集、影响了哪些模型；
- `dataset_diff(a, b)`：两个数据集版本增删了哪些片段、各桶数量变化。
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

KINDS = ("contains", "trained_on", "evaluated", "deployed", "derived")


class Lineage:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.out: dict[str, set[str]] = {}
        self.inc: dict[str, set[str]] = {}
        self.meta: dict[tuple[str, str], dict[str, Any]] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                    self._add(e["src"], e["dst"], e.get("meta", {}) | {"kind": e["kind"]})
                except (ValueError, KeyError):
                    continue

    def _add(self, src: str, dst: str, meta: dict[str, Any]) -> None:
        self.out.setdefault(src, set()).add(dst)
        self.inc.setdefault(dst, set()).add(src)
        self.meta[(src, dst)] = meta

    def link(self, src: str, dst: str, kind: str, **meta: Any) -> None:
        if kind not in KINDS:
            raise ValueError(f"未知关系 {kind}")
        for n in (src, dst):
            if ":" not in n:
                raise ValueError(f"节点 id 需要类型前缀：{n}")
        if dst in self.out.get(src, set()):
            return
        self._add(src, dst, {"kind": kind, **meta})
        with self.path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"src": src, "dst": dst, "kind": kind, "t": time.time(), "meta": meta},
                    ensure_ascii=False,
                )
                + "\n"
            )

    def register_dataset(self, name: str, clips: Iterable[str], **meta: Any) -> str:
        node = f"dataset:{name}"
        for c in clips:
            self.link(f"clip:{c}", node, "contains")
        if meta:
            self.meta[("", node)] = meta
        return node

    def _walk(self, start: str, adj: Mapping[str, set[str]], prefix: str = "") -> list[str]:
        seen, q, out = {start}, deque([start]), []
        while q:
            n = q.popleft()
            for m in adj.get(n, ()):
                if m not in seen:
                    seen.add(m)
                    q.append(m)
                    if not prefix or m.startswith(prefix):
                        out.append(m)
        return sorted(out)

    def upstream(self, node: str, prefix: str = "") -> list[str]:
        return self._walk(node, self.inc, prefix)

    def downstream(self, node: str, prefix: str = "") -> list[str]:
        return self._walk(node, self.out, prefix)

    def clips_of(self, dataset_node: str) -> set[str]:
        return {
            s.split(":", 1)[1] for s in self.inc.get(dataset_node, set()) if s.startswith("clip:")
        }


def dataset_diff(
    lin: Lineage, a: str, b: str, bucket_of: Mapping[str, str] | None = None
) -> dict[str, Any]:
    ca, cb = lin.clips_of(a), lin.clips_of(b)
    out: dict[str, Any] = {
        "added": sorted(cb - ca),
        "removed": sorted(ca - cb),
        "kept": len(ca & cb),
    }
    if bucket_of is not None:

        def cnt(s: set[str]) -> dict[str, int]:
            r: dict[str, int] = {}
            for c in s:
                k = bucket_of.get(c, "?")
                r[k] = r.get(k, 0) + 1
            return r

        ba, bb = cnt(ca), cnt(cb)
        out["buckets"] = {k: [ba.get(k, 0), bb.get(k, 0)] for k in sorted(set(ba) | set(bb))}
    return out


def affected_by_deletion(lin: Lineage, clip_digests: Sequence[str]) -> dict[str, list[str]]:
    """个人数据删除：这些片段进了哪些数据集、哪些模型（需要重训或记录例外）。"""
    ds: set[str] = set()
    models: set[str] = set()
    for c in clip_digests:
        down = lin.downstream(f"clip:{c}")
        ds |= {n for n in down if n.startswith("dataset:")}
        models |= {n for n in down if n.startswith("model:")}
    return {"datasets": sorted(ds), "models": sorted(models)}
