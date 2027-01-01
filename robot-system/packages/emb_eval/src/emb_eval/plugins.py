"""注册 emb_eval 的组件。"""

from __future__ import annotations

from typing import Any

from emb_core.errors import ConfigError
from emb_core.registry import BuildContext, Registry
from emb_eval.human_task import HumanJudgedTask
from emb_eval.recovery import GraspFailureDetector, Perturbation, RecoveringTask
from emb_eval.tasks import SimPickPlaceTask, SimReachTask


class _RecoveringTaskFactory:
    """配置：{type: recovering, inner: {type: sim_pick_place, ...}, max_attempts: 3,
    detector: {lift_m: 0.03, closed_for_s: 0.6} | null, perturbations: [{kind, at_s, ...}]}
    """

    @staticmethod
    def from_config(cfg: dict[str, Any], ctx: BuildContext) -> RecoveringTask:
        params = dict(cfg)
        inner_cfg = params.pop("inner", None)
        if not isinstance(inner_cfg, dict):
            raise ConfigError("recovering 任务需要 inner 任务配置")
        inner = ctx.registry.create("task", inner_cfg, ctx)
        scene = ctx.extras.get("scene")
        if scene is None:
            raise ConfigError("recovering 任务需要仿真场景")
        det_cfg = params.pop("detector", {})
        detector = None
        if det_cfg is not None:
            gripper = getattr(scene, "gripper", None)
            names = ctx.extras.get("action_names") or ()
            if gripper is None:
                raise ConfigError("失败检测需要场景提供夹爪约定（gripper）")
            gi = gripper.index_in([n.split("/", 1)[-1] for n in names])
            detector = GraspFailureDetector(gi, gripper, **dict(det_cfg))
        perturbations = [Perturbation.from_dict(p) for p in params.pop("perturbations", [])]
        return RecoveringTask(inner, scene, detector, perturbations, **params)


def register(registry: Registry) -> None:
    registry.add("task", "sim_reach", SimReachTask)
    registry.add("task", "sim_pick_place", SimPickPlaceTask)
    registry.add("task", "human_judged", HumanJudgedTask)
    registry.add("task", "recovering", _RecoveringTaskFactory)
    # gym 桥接只在被配置选中时导入（需要 gymnasium）
    registry.add_lazy("task", "gym_success", "emb_eval.gym_bridge:GymSuccessTask")
    registry.add_lazy("robot", "gym", "emb_eval.gym_bridge:GymRobot")
