"""Episode 元数据 schema（方案 9.1.3，ADR-0011）。

每个 episode 的 `meta.json` 必须满足本 schema。变更 schema 要升 `SCHEMA_VERSION` 并写 ADR。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from emb_core.errors import ConfigError, ValidationError

SCHEMA_VERSION = 1

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
LIGHTING_VALUES = ("daylight", "night_lamp", "side_light", "mixed", "sim", "unknown")


@dataclass(frozen=True)
class EpisodeMeta:
    """一条示教 / 运行记录的元数据。

    - `task`：语言指令（语言条件策略直接使用）。
    - `object_id` / `position_id` / `lighting`：用于覆盖统计和防泄漏划分。
    - `success`：示教是否成功。失败示教默认不进训练集（方案 9.1.3）。
    - `calibration`：采集时使用的标定文件版本（文件名 → 内容哈希）。
    """

    episode_id: str
    task: str
    robot: str
    fps: float
    num_frames: int
    success: bool
    object_id: str = ""
    position_id: str = ""
    lighting: str = "unknown"
    operator: str = ""
    scene: str = ""
    start_stamp_s: float = 0.0
    state_keys: tuple[str, ...] = ()
    action_names: tuple[str, ...] = ()
    cameras: tuple[str, ...] = ()
    calibration: Mapping[str, str] = field(default_factory=dict)
    notes: str = ""
    tags: tuple[str, ...] = ()
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.episode_id):
            raise ValidationError(
                f"episode_id 只能包含字母数字和 _.-，长度 ≤ 128：{self.episode_id!r}"
            )
        if self.schema_version != SCHEMA_VERSION:
            raise ValidationError(
                f"schema_version 应为 {SCHEMA_VERSION}，实际 {self.schema_version}"
            )
        if not self.task:
            raise ValidationError("task（语言指令）不能为空")
        if self.fps <= 0:
            raise ValidationError(f"fps 必须为正：{self.fps}")
        if self.num_frames < 0:
            raise ValidationError("num_frames 不能为负")
        if self.lighting not in LIGHTING_VALUES:
            raise ValidationError(f"lighting 必须是 {LIGHTING_VALUES} 之一：{self.lighting!r}")
        for name in ("state_keys", "action_names", "cameras", "tags"):
            object.__setattr__(self, name, tuple(str(v) for v in getattr(self, name)))
        object.__setattr__(self, "calibration", dict(self.calibration))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for key in ("state_keys", "action_names", "cameras", "tags"):
            d[key] = list(d[key])
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> EpisodeMeta:
        known = set(EpisodeMeta.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValidationError(f"元数据含未知字段：{sorted(unknown)}")
        missing = {"episode_id", "task", "robot", "fps", "num_frames", "success"} - set(d)
        if missing:
            raise ValidationError(f"元数据缺少字段：{sorted(missing)}")
        try:
            return EpisodeMeta(**dict(d))
        except TypeError as exc:
            raise ValidationError(f"元数据字段类型错误：{exc}") from exc

    @staticmethod
    def load(path: str | Path) -> EpisodeMeta:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"元数据文件不存在：{p}")
        return EpisodeMeta.from_dict(json.loads(p.read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
