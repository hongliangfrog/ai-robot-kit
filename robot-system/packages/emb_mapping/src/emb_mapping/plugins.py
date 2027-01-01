"""注册 emb_mapping 的组件。"""

from __future__ import annotations

from emb_core.registry import Registry
from emb_mapping.localizers import TrajectoryLocalizer
from emb_mapping.semantic_map import ObjectMap


def register(registry: Registry) -> None:
    registry.add("localizer", "trajectory", TrajectoryLocalizer)
    registry.add("semantic_map", "object_map", ObjectMap)
