"""串联转动关节链的正运动学。

链的描述与 URDF 一致：每个关节有 origin（xyz + rpy，相对父连杆）和转轴 axis（关节坐标系中）。
末端连杆再经过可选的 `tool` 变换得到工具中心点（TCP）。

    T_base_tcp = Π_i [ T_origin_i · Rot(axis_i, q_i) ] · T_tool

C++ 运行时（emb_runtime）有一份相同算法的实现，通过 tests/golden/kinematics.json 保持一致。

配置格式（configs/robot/chains/<name>.yaml）::

    name: sim_arm3
    base_frame: base
    tip_frame: tcp
    joints:
      - {name: j1, xyz_m: [0, 0, 0.1], rpy_rad: [0, 0, 0], axis: [0, 0, 1]}
      - ...
    tool: {xyz_m: [0.1, 0, 0], rpy_rad: [0, 0, 0]}
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from emb_core.errors import ConfigError, ValidationError
from emb_core.geometry import Transform, axis_angle_to_matrix
from emb_core.types import FloatArray, as_vector


@dataclass(frozen=True)
class RevoluteJoint:
    """转动关节。"""

    name: str
    origin: Transform
    axis: FloatArray

    def __post_init__(self) -> None:
        axis = as_vector(self.axis, f"{self.name}.axis", 3)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            raise ValidationError(f"关节 {self.name} 的转轴长度为零")
        normalized = axis / norm
        normalized.setflags(write=False)
        object.__setattr__(self, "axis", normalized)


@dataclass(frozen=True)
class KinematicChain:
    """串联转动关节链。"""

    name: str
    joints: tuple[RevoluteJoint, ...]
    tool: Transform = field(default_factory=Transform.identity)
    base_frame: str = "base"
    tip_frame: str = "tcp"

    @property
    def num_joints(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    def forward(self, q_rad: Sequence[float] | FloatArray) -> Transform:
        """正运动学：返回 T_base_tcp。"""
        q = as_vector(q_rad, "q_rad", self.num_joints)
        rot = np.eye(3)
        trans = np.zeros(3)
        for joint, angle in zip(self.joints, q, strict=True):
            # T = T * origin
            trans = rot @ joint.origin.translation_m + trans
            rot = rot @ joint.origin.rotation
            # T = T * Rot(axis, q)
            rot = rot @ axis_angle_to_matrix(joint.axis, float(angle))
        trans = rot @ self.tool.translation_m + trans
        rot = rot @ self.tool.rotation
        return Transform(rot, trans)

    def tcp_position_m(self, q_rad: Sequence[float] | FloatArray) -> FloatArray:
        """TCP 在基座坐标系中的位置 (3,)。"""
        return self.forward(q_rad).translation_m

    @staticmethod
    def from_dict(cfg: Mapping[str, Any]) -> KinematicChain:
        try:
            joints = tuple(
                RevoluteJoint(
                    name=str(j["name"]),
                    origin=Transform.from_xyz_rpy(
                        j.get("xyz_m", [0, 0, 0]), j.get("rpy_rad", [0, 0, 0])
                    ),
                    axis=np.asarray(j["axis"], dtype=np.float64),
                )
                for j in cfg["joints"]
            )
            tool_cfg = cfg.get("tool") or {}
            tool = Transform.from_xyz_rpy(
                tool_cfg.get("xyz_m", [0, 0, 0]), tool_cfg.get("rpy_rad", [0, 0, 0])
            )
        except (KeyError, TypeError) as exc:
            raise ConfigError(f"运动学链配置不完整：{exc}") from exc
        if not joints:
            raise ConfigError("运动学链至少需要一个关节")
        return KinematicChain(
            name=str(cfg.get("name", "chain")),
            joints=joints,
            tool=tool,
            base_frame=str(cfg.get("base_frame", "base")),
            tip_frame=str(cfg.get("tip_frame", "tcp")),
        )

    @staticmethod
    def from_yaml(path: str | Path) -> KinematicChain:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"找不到运动学链文件：{p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ConfigError(f"运动学链文件格式错误：{p}")
        return KinematicChain.from_dict(data)
