"""长期记忆（差距 §2 世界模型）：自动学习"某类物体常在哪张台面"，替代手写的 `likely_surfaces` 常识表。

每次在台面上看到某类物体（或把它放到某张台面上）就记一笔；查询时按**时间衰减的频率**排序：
最近常见的位置权重高，很久以前的逐渐淡出（家里的东西会换地方）。没有数据时回退到常识表（先验）。

持久化为 JSON（本机 `$EMB_DATA_DIR/memory/placement.json`），重启不丢。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PlacementMemory:
    half_life_s: float = 7 * 24 * 3600.0  # 一周前的观测权重减半
    prior_weight: float = 0.5  # 常识先验相当于多少次观测
    # {类别: {台面: [(时间, 权重), ...]}}
    events: dict[str, dict[str, list[tuple[float, float]]]] = field(default_factory=dict)
    max_events: int = 200

    def observe(self, category: str, surface: str, stamp_s: float, weight: float = 1.0) -> None:
        if not category or not surface or category == "object":
            return
        lst = self.events.setdefault(category, {}).setdefault(surface, [])
        lst.append((float(stamp_s), float(weight)))
        if len(lst) > self.max_events:
            del lst[: len(lst) - self.max_events]

    def scores(self, category: str, now_s: float, prior: Sequence[str] = ()) -> dict[str, float]:
        lam = math.log(2) / max(self.half_life_s, 1.0)
        out: dict[str, float] = {}
        for surface, evs in self.events.get(category, {}).items():
            out[surface] = sum(w * math.exp(-lam * max(0.0, now_s - t)) for t, w in evs)
        # 常识先验：排名越靠前权重越大
        for i, s in enumerate(prior):
            out[s] = out.get(s, 0.0) + self.prior_weight / (i + 1)
        return out

    def likely(
        self,
        category: str,
        now_s: float,
        prior: Sequence[str] = (),
        surfaces: Sequence[str] | None = None,
    ) -> list[str]:
        sc = self.scores(category, now_s, prior)
        ranked = sorted(sc, key=lambda s: -sc[s])
        if surfaces is not None:
            ranked = [s for s in ranked if s in surfaces] + [s for s in surfaces if s not in sc]
        return ranked

    def to_dict(self) -> dict[str, object]:
        return {
            "half_life_s": self.half_life_s,
            "prior_weight": self.prior_weight,
            "events": {
                c: {s: [list(e) for e in evs] for s, evs in d.items()}
                for c, d in self.events.items()
            },
        }

    @staticmethod
    def from_dict(d: Mapping[str, object]) -> PlacementMemory:
        ev = d.get("events") or {}
        m = PlacementMemory(
            float(d.get("half_life_s", 7 * 24 * 3600.0)),  # type: ignore[arg-type]
            float(d.get("prior_weight", 0.5)),  # type: ignore[arg-type]
        )
        for c, sd in dict(ev).items():  # type: ignore[call-overload]
            for s, evs in dict(sd).items():
                m.events.setdefault(str(c), {})[str(s)] = [(float(t), float(w)) for t, w in evs]
        return m

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)  # 原子替换：断电不会写坏

    @staticmethod
    def load(path: str | Path) -> PlacementMemory:
        p = Path(path)
        if not p.is_file():
            return PlacementMemory()
        return PlacementMemory.from_dict(json.loads(p.read_text(encoding="utf-8")))
