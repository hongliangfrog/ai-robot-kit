"""任务执行：校验计划 → 顺序执行技能 → 失败重试 → 可选重规划（ADR-0013）。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from emb_core.errors import PlanningError
from emb_core.interfaces import Plan, Planner, Skill, SkillResult, SkillStatus
from emb_core.log import get_logger
from emb_task.catalog import SkillCatalog, apply_effects, validate_plan

_log = get_logger(__name__)


@dataclass
class StepRecord:
    index: int
    skill: str
    args: Mapping[str, Any]
    attempts: int
    result: SkillResult


@dataclass
class TaskResult:
    instruction: str
    success: bool
    reason: str
    plans: list[Plan] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def replans(self) -> int:
        return max(0, len(self.plans) - 1)


class TaskExecutor:
    """顺序执行计划。

    - 每步失败（FAILED）最多重试 `max_retries` 次；ABORTED（安全停止）**不重试**，任务直接中止。
    - `max_replans > 0` 时，某步重试耗尽后把失败信息交给规划器重新规划剩余任务。
    """

    def __init__(
        self,
        skills: Mapping[str, Skill],
        catalog: SkillCatalog,
        planner: Planner,
        max_retries: int = 1,
        max_replans: int = 0,
    ) -> None:
        missing = [n for n in catalog.names if n not in skills]
        if missing:
            _log.warning("技能目录中的技能没有实现", extra={"fields": {"missing": missing}})
        self._skills = dict(skills)
        self._catalog = catalog
        self._planner = planner
        self._max_retries = int(max_retries)
        self._max_replans = int(max_replans)

    def run(
        self, instruction: str, state: Mapping[str, Any] | None = None, scene: Any = None
    ) -> TaskResult:
        t0 = time.perf_counter()
        cur_state = dict(state or {})
        result = TaskResult(instruction=instruction, success=False, reason="")
        context: dict[str, Any] = {"state": cur_state, "scene": scene}
        try:
            plan = self._planner.plan(instruction, context)
            validate_plan(plan, self._catalog, cur_state)
        except PlanningError as exc:
            result.reason = f"planning_failed: {exc}"
            result.duration_s = time.perf_counter() - t0
            return result
        result.plans.append(plan)
        step_index = 0
        queue = list(plan.steps)
        while queue:
            step = queue.pop(0)
            step_index += 1
            skill = self._skills.get(step.skill)
            if skill is None:
                result.reason = f"skill_not_implemented: {step.skill}"
                break
            attempts = 0
            res = SkillResult(SkillStatus.FAILED, "not_run")
            while attempts <= self._max_retries:
                attempts += 1
                try:
                    res = skill.execute(step.args)
                except PlanningError as exc:
                    # 加固第 3 轮：技能内部未捕获的规划失败（逆解 / 路径）按"该步失败"处理，走正常的重试 / 重规划，
                    # 而不是让异常打断整个任务。设备异常（HardwareError）不在这里吞：必须向上进入安全停止路径
                    res = SkillResult(SkillStatus.FAILED, f"planning_error: {exc}")
                if res.ok or res.status is SkillStatus.ABORTED:
                    break
            result.steps.append(StepRecord(step_index, step.skill, dict(step.args), attempts, res))
            if res.ok:
                spec = self._catalog.get(step.skill)
                if spec is not None:
                    cur_state = apply_effects(spec, step.args, cur_state)
                continue
            if res.status is SkillStatus.ABORTED:
                result.reason = f"aborted_at_step_{step_index}: {res.reason}"
                break
            if result.replans < self._max_replans:
                context = {
                    "state": cur_state,
                    "scene": scene,
                    "failure": {"skill": step.skill, "args": dict(step.args), "reason": res.reason},
                }
                try:
                    new_plan = self._planner.plan(instruction, context)
                    validate_plan(new_plan, self._catalog, cur_state)
                except PlanningError as exc:
                    result.reason = f"replanning_failed: {exc}"
                    break
                result.plans.append(new_plan)
                queue = list(new_plan.steps)
                continue
            result.reason = f"failed_at_step_{step_index}: {res.reason}"
            break
        else:
            result.success = True
            result.reason = "completed"
        result.duration_s = time.perf_counter() - t0
        return result
