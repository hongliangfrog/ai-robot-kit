"""物体级语义地图 `ObjectMap`（方案 Q6，ADR-0014）。

- 关联：同类别中距离最近、且小于 `association_radius_m` 的实例；否则新建实例。
- 位置融合：按检测分数加权的递推平均 p ← (W·p + s·x) / (W + s)，W 累计权重（上限 `max_weight`，
  使旧观测逐渐被新观测替代，物体被移动后位置能跟上）。
- 置信度：c ← c + gain·s·(1 - c)；`mark_missing` 时 c ← c·decay，低于 `min_confidence` 删除。
- 过期：`prune(now_s)` 删除超过 `max_age_s` 未被观测的物体。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from emb_core.errors import ValidationError
from emb_core.interfaces import ObjectInstance
from emb_core.types import FloatArray, as_vector


@dataclass
class _Track:
    object_id: int
    label: str
    position_m: FloatArray
    weight: float
    confidence: float
    first_seen_s: float
    last_seen_s: float
    observations: int

    def snapshot(self) -> ObjectInstance:
        pos = self.position_m.copy()
        pos.setflags(write=False)
        return ObjectInstance(
            object_id=self.object_id,
            label=self.label,
            position_m=pos,
            confidence=self.confidence,
            first_seen_s=self.first_seen_s,
            last_seen_s=self.last_seen_s,
            observations=self.observations,
        )


class ObjectMap:
    """物体级语义地图（地图坐标系）。"""

    def __init__(
        self,
        association_radius_m: float = 0.15,
        min_score: float = 0.3,
        confidence_gain: float = 0.5,
        missing_decay: float = 0.6,
        min_confidence: float = 0.1,
        max_weight: float = 20.0,
        max_age_s: float | None = None,
    ) -> None:
        if association_radius_m <= 0:
            raise ValidationError("association_radius_m 必须为正")
        if not 0 < missing_decay < 1:
            raise ValidationError("missing_decay 应在 (0, 1)")
        if not 0 < confidence_gain <= 1:
            raise ValidationError("confidence_gain 应在 (0, 1]")
        self.radius_m = float(association_radius_m)
        self.min_score = float(min_score)
        self.gain = float(confidence_gain)
        self.decay = float(missing_decay)
        self.min_confidence = float(min_confidence)
        self.max_weight = float(max_weight)
        self.max_age_s = None if max_age_s is None else float(max_age_s)
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def __len__(self) -> int:
        return len(self._tracks)

    def _nearest(self, label: str, position: FloatArray) -> _Track | None:
        best: _Track | None = None
        best_d = self.radius_m
        for t in self._tracks.values():
            if t.label != label:
                continue
            d = float(np.linalg.norm(t.position_m - position))
            if d <= best_d:
                best, best_d = t, d
        return best

    def observe(self, label: str, position_m: FloatArray, stamp_s: float, score: float) -> int:
        """融合一次观测，返回物体 id；分数低于 `min_score` 的观测被忽略并返回 -1。"""
        if not label:
            raise ValidationError("label 不能为空")
        if not 0.0 <= score <= 1.0:
            raise ValidationError(f"score 应在 [0, 1]：{score}")
        pos = np.array(as_vector(position_m, "position_m", 3))
        if score < self.min_score:
            return -1
        track = self._nearest(label, pos)
        if track is None:
            track = _Track(
                object_id=self._next_id,
                label=label,
                position_m=pos,
                weight=score,
                confidence=self.gain * score,
                first_seen_s=float(stamp_s),
                last_seen_s=float(stamp_s),
                observations=1,
            )
            self._tracks[track.object_id] = track
            self._next_id += 1
            return track.object_id
        w = min(track.weight, self.max_weight)
        track.position_m = (w * track.position_m + score * pos) / (w + score)
        track.weight = w + score
        track.confidence = track.confidence + self.gain * score * (1.0 - track.confidence)
        track.last_seen_s = max(track.last_seen_s, float(stamp_s))
        track.observations += 1
        return track.object_id

    def query(self, label: str | None = None) -> Sequence[ObjectInstance]:
        tracks = [t for t in self._tracks.values() if label is None or t.label == label]
        tracks.sort(key=lambda t: (-t.confidence, t.object_id))
        return [t.snapshot() for t in tracks]

    def get(self, object_id: int) -> ObjectInstance | None:
        t = self._tracks.get(object_id)
        return None if t is None else t.snapshot()

    def forget(self, label: str) -> int:
        """删除某类别的全部物体（被抓起带走后，旧位置不再有效），返回删除数。"""
        ids = [i for i, t in self._tracks.items() if t.label == label]
        for i in ids:
            del self._tracks[i]
        return len(ids)

    def mark_missing(self, object_id: int, stamp_s: float) -> None:
        t = self._tracks.get(object_id)
        if t is None:
            return
        t.confidence *= self.decay
        if t.confidence < self.min_confidence:
            del self._tracks[object_id]

    def prune(self, now_s: float) -> list[int]:
        """删除超过 `max_age_s` 未观测的物体，返回被删除的 id。"""
        if self.max_age_s is None:
            return []
        stale = [i for i, t in self._tracks.items() if now_s - t.last_seen_s > self.max_age_s]
        for i in stale:
            del self._tracks[i]
        return stale

    def visible_candidates(self, is_visible: Any, stamp_s: float) -> list[int]:
        """对当前视野内应能看到、但本帧没有观测到的物体调用 `mark_missing`。

        `is_visible(position_m) -> bool` 由调用方提供（通常用相机位姿 + 内参 + 深度判断）。
        应在本帧所有 `observe` 之后调用。返回被标记的 id。
        """
        marked = []
        for t in list(self._tracks.values()):
            if t.last_seen_s < stamp_s and bool(is_visible(t.position_m)):
                marked.append(t.object_id)
                self.mark_missing(t.object_id, stamp_s)
        return marked

    def to_dict(self) -> dict[str, Any]:
        return {
            "objects": [
                {
                    "object_id": o.object_id,
                    "label": o.label,
                    "position_m": [float(v) for v in o.position_m],
                    "confidence": o.confidence,
                    "first_seen_s": o.first_seen_s,
                    "last_seen_s": o.last_seen_s,
                    "observations": o.observations,
                }
                for o in self.query()
            ]
        }


def evaluate_object_map(
    predicted: Sequence[ObjectInstance],
    ground_truth: Sequence[tuple[str, Sequence[float]]],
    match_radius_m: float = 0.1,
) -> dict[str, float]:
    """语义地图评测（方案第 9 节）：物体位置误差、召回率、精确率。

    贪心匹配：同类别、距离 < match_radius_m，按距离从小到大一对一匹配。
    """
    pairs: list[tuple[float, int, int]] = []
    for i, p in enumerate(predicted):
        for j, (label, pos) in enumerate(ground_truth):
            if p.label == label:
                d = float(
                    np.linalg.norm(np.asarray(p.position_m) - np.asarray(pos, dtype=np.float64))
                )
                if d < match_radius_m:
                    pairs.append((d, i, j))
    pairs.sort()
    used_p: set[int] = set()
    used_g: set[int] = set()
    errors: list[float] = []
    for d, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            errors.append(d)
    n_gt, n_pred = len(ground_truth), len(predicted)
    return {
        "recall": len(errors) / n_gt if n_gt else float("nan"),
        "precision": len(errors) / n_pred if n_pred else float("nan"),
        "mean_error_m": float(np.mean(errors)) if errors else float("nan"),
        "max_error_m": float(np.max(errors)) if errors else float("nan"),
        "matched": float(len(errors)),
    }


def copy_instance(o: ObjectInstance, **changes: Any) -> ObjectInstance:
    return replace(o, **changes)
