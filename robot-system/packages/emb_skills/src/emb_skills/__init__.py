"""emb_skills：L3 技能层。

`ControlLoop` 是仿真、真机、遥操作、评测共用的唯一执行路径。
"""

from __future__ import annotations

from emb_skills.loop import ControlLoop, LoopConfig, LoopResult, StepVerdict
from emb_skills.skills import BaseMoveSkill, JointMoveSkill, PolicySkill

__all__ = [
    "BaseMoveSkill",
    "ControlLoop",
    "JointMoveSkill",
    "LoopConfig",
    "LoopResult",
    "PolicySkill",
    "StepVerdict",
]
