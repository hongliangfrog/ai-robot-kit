"""注册 emb_safety 的组件（供自定义组合过滤器时使用）。"""

from __future__ import annotations

from emb_core.registry import Registry
from emb_safety.chain import PassThroughFilter
from emb_safety.filters import EffortGuard, JointLimitFilter, VelocityLimitFilter


def register(registry: Registry) -> None:
    registry.add("safety_filter", "joint_limit", JointLimitFilter)
    registry.add("safety_filter", "velocity_limit", VelocityLimitFilter)
    registry.add("safety_filter", "effort", EffortGuard)
    registry.add("safety_filter", "pass_through", PassThroughFilter)
