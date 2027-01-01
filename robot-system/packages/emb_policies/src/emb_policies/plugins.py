"""注册 emb_policies 的组件。

`action_names` 可以不写在配置里：应用层创建策略前把机器人的动作名放进
`BuildContext.extras["action_names"]`，下面的工厂会自动使用。
"""

from __future__ import annotations

from typing import Any

from emb_core.errors import ConfigError
from emb_core.registry import BuildContext, Registry
from emb_policies.remote import RemotePolicy
from emb_policies.scripted import (
    GoalReachPolicy,
    HoldPolicy,
    OffsetPolicy,
    ReplayPolicy,
    ScriptedPickPlacePolicy,
)
from emb_policies.teleop import LeaderFollowerPolicy


def _with_action_names(cls: type[Any]) -> Any:
    class _Factory:
        @staticmethod
        def from_config(cfg: dict[str, Any], ctx: BuildContext) -> Any:
            params = dict(cfg)
            if "action_names" not in params:
                names = ctx.extras.get("action_names")
                if not names:
                    raise ConfigError(
                        f"{cls.__name__} 需要 action_names（通常由机器人配置自动提供）"
                    )
                params["action_names"] = list(names)
            return cls(**params)

    _Factory.__name__ = cls.__name__
    return _Factory


def register(registry: Registry) -> None:
    registry.add("policy", "hold", _with_action_names(HoldPolicy))
    registry.add("policy", "goal_reach", _with_action_names(GoalReachPolicy))
    registry.add("policy", "replay", _with_action_names(ReplayPolicy))
    registry.add("policy", "offset", _with_action_names(OffsetPolicy))
    registry.add("policy", "leader_follower", LeaderFollowerPolicy)
    registry.add("policy", "scripted_pick_place", ScriptedPickPlacePolicy)
    registry.add("policy", "remote", RemotePolicy)
    registry.add_lazy("policy", "lerobot", "emb_policies.lerobot_policy:LeRobotPolicy")
    registry.add_lazy("policy", "runtime", "emb_policies.runtime_policy:RuntimePolicy")
