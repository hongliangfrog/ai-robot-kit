"""emb_safety：L2 安全过滤链。

所有下发到硬件的指令都必须经过 `SafetyChain`。配置格式见 `emb_safety.config`。
"""

from __future__ import annotations

from emb_safety.base_filter import BaseSafetyDecision, BaseSafetyFilter, SafeBase
from emb_safety.chain import PassThroughFilter, SafetyChain, SafetyStats
from emb_safety.config import SCHEMA_VERSION, build_chain, load_chain, resolve_config
from emb_safety.estop import KeyboardEStopListener, SoftwareEStop
from emb_safety.filters import (
    EffortGuard,
    JointLimitFilter,
    VelocityLimitFilter,
    WorkspaceFilter,
    hold_command,
)

__all__ = [
    "SCHEMA_VERSION",
    "BaseSafetyDecision",
    "BaseSafetyFilter",
    "EffortGuard",
    "JointLimitFilter",
    "KeyboardEStopListener",
    "PassThroughFilter",
    "SafeBase",
    "SafetyChain",
    "SafetyStats",
    "SoftwareEStop",
    "VelocityLimitFilter",
    "WorkspaceFilter",
    "build_chain",
    "hold_command",
    "load_chain",
    "resolve_config",
]
