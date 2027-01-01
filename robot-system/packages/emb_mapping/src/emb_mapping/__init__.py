"""emb_mapping：轨迹评测（ATE / RPE）、定位器适配、物体级语义地图（ADR-0014）。"""

from __future__ import annotations

from emb_mapping.localizers import CallbackLocalizer, OdometryLocalizer, TrajectoryLocalizer
from emb_mapping.projection import (
    backproject,
    box_depth_m,
    detection_to_map,
    make_visibility_check,
    project,
)
from emb_mapping.semantic_map import ObjectMap, evaluate_object_map
from emb_mapping.trajectory import (
    ErrorStats,
    SlamMetrics,
    Trajectory,
    align,
    associate,
    ate,
    evaluate,
    read_tum,
    rpe,
    umeyama,
    write_tum,
)

__all__ = [
    "CallbackLocalizer",
    "ErrorStats",
    "ObjectMap",
    "OdometryLocalizer",
    "SlamMetrics",
    "Trajectory",
    "TrajectoryLocalizer",
    "align",
    "associate",
    "ate",
    "backproject",
    "box_depth_m",
    "detection_to_map",
    "evaluate",
    "evaluate_object_map",
    "make_visibility_check",
    "project",
    "read_tum",
    "rpe",
    "umeyama",
    "write_tum",
]
