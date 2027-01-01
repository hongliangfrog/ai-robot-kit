"""emb_data：episode 元数据 schema、录制、质检、覆盖统计、防泄漏划分、格式导出（ADR-0011）。

LeRobotDataset 导出（`emb_data.lerobot_export`）需要可选依赖，按需导入。
"""

from __future__ import annotations

from emb_data.episode import (
    Episode,
    EpisodeRecorder,
    file_digest,
    iter_episode_dirs,
    read_episode,
    write_episode,
)
from emb_data.quality import Issue, QualityReport, QualityThresholds, check_episode
from emb_data.schema import LIGHTING_VALUES, SCHEMA_VERSION, EpisodeMeta
from emb_data.splits import Coverage, Split, check_no_leakage, coverage, split_by_group

__all__ = [
    "LIGHTING_VALUES",
    "SCHEMA_VERSION",
    "Coverage",
    "Episode",
    "EpisodeMeta",
    "EpisodeRecorder",
    "Issue",
    "QualityReport",
    "QualityThresholds",
    "Split",
    "check_episode",
    "check_no_leakage",
    "coverage",
    "file_digest",
    "iter_episode_dirs",
    "read_episode",
    "split_by_group",
    "write_episode",
]
