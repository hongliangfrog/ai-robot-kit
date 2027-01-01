"""夹爪约定（仿真与真机共用）。

夹爪在关节向量中是一维（与 LeRobot SO-101 一致），这里给它"开 / 合"语义，
供任务判定和脚本专家使用；策略看到的仍是普通关节向量，不需要特殊处理。

配置（机器人配置中每个机械臂可选）::

    gripper: {joint: gripper, open_rad: 1.2, closed_rad: 0.0}
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from emb_core.errors import ConfigError


@dataclass(frozen=True)
class GripperSpec:
    """夹爪关节在关节向量中的位置和开合角度。"""

    joint: str
    open_rad: float
    closed_rad: float

    def __post_init__(self) -> None:
        if self.open_rad == self.closed_rad:
            raise ConfigError("夹爪 open_rad 与 closed_rad 不能相等")

    def index_in(self, joint_names: Sequence[str]) -> int:
        try:
            return list(joint_names).index(self.joint)
        except ValueError as exc:
            raise ConfigError(f"关节 {list(joint_names)} 中没有夹爪关节 {self.joint!r}") from exc

    def position(self, opening: float) -> float:
        """开合度 [0 闭合, 1 张开] → 关节角。"""
        u = min(1.0, max(0.0, float(opening)))
        return self.closed_rad + u * (self.open_rad - self.closed_rad)

    def opening(self, position_rad: float) -> float:
        """关节角 → 开合度 [0, 1]。"""
        u = (float(position_rad) - self.closed_rad) / (self.open_rad - self.closed_rad)
        return min(1.0, max(0.0, u))

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> GripperSpec:
        try:
            return GripperSpec(str(d["joint"]), float(d["open_rad"]), float(d["closed_rad"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"夹爪配置应为 {{joint, open_rad, closed_rad}}：{exc}") from exc
