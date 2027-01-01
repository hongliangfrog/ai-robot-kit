"""数据集划分与覆盖统计（方案 9.1.2、9.1.5）。

**按物体和位置划分，不按 episode 随机划分**：同一个（物体, 位置）组合的所有 episode 只出现在一个集合中，
避免同一场景泄漏到评测集。评测集可以指定"未见物体"，这些物体的所有 episode 都进评测集。
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from emb_core.errors import ValidationError
from emb_data.schema import EpisodeMeta


@dataclass
class Split:
    train: list[str] = field(default_factory=list)
    val: list[str] = field(default_factory=list)
    test: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, list[str]]:
        return {"train": self.train, "val": self.val, "test": self.test, "excluded": self.excluded}


def _group_bucket(key: str, seed: int) -> float:
    """组键 → [0, 1) 的确定性值（与 Python hash 随机化无关）。"""
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def split_by_group(
    metas: Iterable[EpisodeMeta],
    val_fraction: float = 0.1,
    unseen_objects: Sequence[str] = (),
    unseen_positions: Sequence[str] = (),
    include_failures: bool = False,
    seed: int = 0,
) -> Split:
    """按（物体, 位置）分组划分。

    - `unseen_objects` / `unseen_positions` 中的 episode 全部进 test。
    - 其余组按确定性哈希分到 train / val。
    - 失败示教默认 excluded（方案 9.1.3）。
    """
    if not 0 <= val_fraction < 1:
        raise ValidationError("val_fraction 应在 [0, 1)")
    split = Split()
    unseen_o, unseen_p = set(unseen_objects), set(unseen_positions)
    seen_ids: set[str] = set()
    for m in metas:
        if m.episode_id in seen_ids:
            raise ValidationError(f"episode_id 重复：{m.episode_id}")
        seen_ids.add(m.episode_id)
        if not m.success and not include_failures:
            split.excluded.append(m.episode_id)
        elif m.object_id in unseen_o or m.position_id in unseen_p:
            split.test.append(m.episode_id)
        elif _group_bucket(f"{m.object_id}|{m.position_id}", seed) < val_fraction:
            split.val.append(m.episode_id)
        else:
            split.train.append(m.episode_id)
    for part in (split.train, split.val, split.test, split.excluded):
        part.sort()
    return split


def check_no_leakage(metas: Iterable[EpisodeMeta], split: Split) -> list[str]:
    """检查任一（物体, 位置）组是否同时出现在两个集合中，返回问题列表（空 = 通过）。"""
    by_id = {m.episode_id: m for m in metas}
    owner: dict[str, str] = {}
    problems: list[str] = []
    for part_name in ("train", "val", "test"):
        for eid in getattr(split, part_name):
            m = by_id[eid]
            key = f"{m.object_id}|{m.position_id}"
            prev = owner.setdefault(key, part_name)
            if prev != part_name:
                problems.append(f"组 {key} 同时出现在 {prev} 和 {part_name}")
    return sorted(set(problems))


@dataclass
class Coverage:
    """覆盖统计：用于发现采集缺口（方案 9.1.4 覆盖热力图）。"""

    by_object: dict[str, int]
    by_position: dict[str, int]
    by_lighting: dict[str, int]
    grid: dict[tuple[str, str], int]
    successes: int
    failures: int

    def missing_cells(
        self, objects: Sequence[str], positions: Sequence[str], min_count: int = 1
    ) -> list[tuple[str, str]]:
        """计划覆盖的（物体, 位置）中数量不足 `min_count` 的组合。"""
        return [(o, p) for o in objects for p in positions if self.grid.get((o, p), 0) < min_count]

    def render_markdown(self) -> str:
        objects = sorted(self.by_object)
        positions = sorted(self.by_position)
        lines = [
            f"成功 {self.successes} 条，失败 {self.failures} 条",
            "",
            "| 物体 \\ 位置 | " + " | ".join(positions) + " | 合计 |",
            "|---" * (len(positions) + 2) + "|",
        ]
        for o in objects:
            row = [str(self.grid.get((o, p), 0)) for p in positions]
            lines.append(f"| {o} | " + " | ".join(row) + f" | {self.by_object[o]} |")
        lines += ["", "光照：" + "、".join(f"{k} {v}" for k, v in sorted(self.by_lighting.items()))]
        return "\n".join(lines) + "\n"


def coverage(metas: Iterable[EpisodeMeta], successes_only: bool = True) -> Coverage:
    ms = list(metas)
    used = [m for m in ms if m.success or not successes_only]
    grid: Counter[tuple[str, str]] = Counter((m.object_id, m.position_id) for m in used)
    return Coverage(
        by_object=dict(Counter(m.object_id for m in used)),
        by_position=dict(Counter(m.position_id for m in used)),
        by_lighting=dict(Counter(m.lighting for m in used)),
        grid=dict(grid),
        successes=sum(1 for m in ms if m.success),
        failures=sum(1 for m in ms if not m.success),
    )
