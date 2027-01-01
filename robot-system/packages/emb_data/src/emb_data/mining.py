"""数据挖掘（数据闭环 D5）：从数据湖里找"最值得训练 / 修复"的片段。

- `similar(catalog, digest, k)`：嵌入余弦近邻（"再给我 50 个像这个失败的"）；
- `hardness(...)`：难例打分 = 失败权重 + 低置信 + 模型分歧（影子模式）+ 罕见度（所在桶样本少）；
- `coverage_gaps(catalog, dims, min_per_cell)`：按维度组合（技能 × 场所 × 物体类别）统计，低于阈值的格子；
- `collection_tasks(gaps)`：把缺口转成主动采集任务单（"在 A 院区用红杯子做 20 次抓取示教"）；
- `select_for_training(...)`：难例优先 + 每桶上限配平 + 随机保留一部分普通样本（防止遗忘）。
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def similar(catalog: Any, digest: str, k: int = 20) -> list[tuple[str, float]]:
    ids, E = catalog.embeddings()
    if digest not in ids or not len(ids):
        return []
    q = E[ids.index(digest)]
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    s = En @ (q / max(float(np.linalg.norm(q)), 1e-9))
    order = [i for i in np.argsort(-s) if ids[i] != digest][:k]
    return [(ids[i], float(s[i])) for i in order]


def hardness(row: dict[str, Any], bucket_size: int, divergence: float = 0.0) -> float:
    code = str(row.get("error_code") or "")
    fail = 1.0 if row.get("outcome") == "failed" or code.startswith("E-") else 0.0
    conf = row.get("label_conf")
    low_conf = 1.0 - float(conf) if conf is not None else 0.3
    rare = 1.0 / np.sqrt(max(1, bucket_size))
    return float(2.0 * fail + low_conf + 1.5 * min(divergence, 1.0) + rare)


@dataclass
class Gap:
    cell: tuple[str, ...]
    have: int
    need: int


def coverage_gaps(
    rows: Sequence[dict[str, Any]],
    dims: Sequence[str],
    min_per_cell: int = 20,
    expected: dict[str, Sequence[str]] | None = None,
    successes_only: bool = True,
) -> list[Gap]:
    """`expected[dim]` 给出每个维度应覆盖的取值（不给则用出现过的取值）。"""
    rs = [r for r in rows if not successes_only or r.get("outcome") in ("succeeded", "demo", "")]
    values = {
        d: list((expected or {}).get(d) or sorted({str(r.get(d, "")) for r in rs})) for d in dims
    }
    cnt: dict[tuple[str, ...], int] = {}
    for r in rs:
        key = tuple(str(r.get(d, "")) for d in dims)
        cnt[key] = cnt.get(key, 0) + 1
    out = []
    for cell in itertools.product(*[values[d] for d in dims]):
        have = cnt.get(tuple(cell), 0)
        if have < min_per_cell:
            out.append(Gap(tuple(cell), have, min_per_cell - have))
    return sorted(out, key=lambda g: -g.need)


def collection_tasks(
    gaps: Sequence[Gap], dims: Sequence[str], max_tasks: int = 20
) -> list[dict[str, Any]]:
    return [
        {
            "what": dict(zip(dims, g.cell)),
            "episodes": g.need,
            "text": "采集 "
            + "，".join(f"{d}={v}" for d, v in zip(dims, g.cell))
            + f"：{g.need} 条",
        }
        for g in gaps[:max_tasks]
    ]


def select_for_training(
    rows: Sequence[dict[str, Any]],
    per_bucket_cap: int = 200,
    replay_fraction: float = 0.2,
    divergence: dict[str, float] | None = None,
    seed: int = 0,
) -> list[str]:
    """难例优先 + 每桶上限；另外随机保留 `replay_fraction` 的普通样本。返回 digest 列表（确定性）。"""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        buckets.setdefault(
            f"{r.get('skill', '')}|{r.get('error_code', '') or r.get('outcome', '')}", []
        ).append(r)
    dv = divergence or {}
    chosen: list[str] = []
    rest: list[str] = []
    for _b, lst in sorted(buckets.items()):
        scored = sorted(lst, key=lambda r: -hardness(r, len(lst), dv.get(r["digest"], 0.0)))
        chosen += [r["digest"] for r in scored[:per_bucket_cap]]
        rest += [r["digest"] for r in scored[per_bucket_cap:]]
    rng = random.Random(seed)
    rng.shuffle(rest)
    chosen += rest[: int(len(chosen) * replay_fraction)]
    return chosen
