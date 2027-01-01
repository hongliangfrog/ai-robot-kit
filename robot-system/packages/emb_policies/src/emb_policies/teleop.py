"""主从臂遥操作策略：从臂跟随主臂的关节位置。

主臂作为只读设备（`Arm` 接口，通常是 `SO101Arm(role="leader")`），每次 `act()` 读取一次。
输出仍然是普通动作块，因此遥操作与自主策略走**同一条控制循环和同一条安全链**。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.interfaces import Arm, PolicySpec
from emb_core.registry import BuildContext
from emb_core.types import ActionChunk, Observation, as_vector


class LeaderFollowerPolicy:
    """从臂目标 = 主臂位置 * scale + offset（按关节）。"""

    def __init__(
        self,
        leader: Arm,
        action_names: Sequence[str],
        scale: Sequence[float] | None = None,
        offset_rad: Sequence[float] | None = None,
        dt_s: float = 1.0 / 30.0,
    ) -> None:
        n = len(action_names)
        if len(leader.joint_names) != n:
            raise ValidationError(f"主臂 {len(leader.joint_names)} 个关节，从臂动作维度 {n}")
        self._leader = leader
        self._scale = as_vector(scale if scale is not None else np.ones(n), "scale", n)
        self._offset = as_vector(
            offset_rad if offset_rad is not None else np.zeros(n), "offset_rad", n
        )
        self._spec = PolicySpec(action_names=tuple(action_names), horizon=1, dt_s=float(dt_s))

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> LeaderFollowerPolicy:
        params = dict(cfg)
        leader_cfg = params.pop("leader", None)
        if not isinstance(leader_cfg, dict):
            raise ConfigError("遥操作策略需要 leader 设备配置")
        leader = ctx.registry.create("arm", {"name": "leader", **leader_cfg}, ctx)
        names = params.pop("action_names", None) or ctx.extras.get("action_names")
        if not names:
            raise ConfigError("遥操作策略需要 action_names（通常由机器人配置自动提供）")
        return cls(leader=leader, action_names=names, **params)

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    @property
    def leader(self) -> Arm:
        return self._leader

    def reset(self) -> None:
        if not self._leader.is_connected:
            self._leader.connect()

    def act(self, obs: Observation) -> ActionChunk:
        q = np.asarray(self._leader.read_state().position_rad) * self._scale + self._offset
        return ActionChunk(obs.stamp_s, self._spec.dt_s, q, self._spec.action_names)

    def close(self) -> None:
        self._leader.disconnect()
