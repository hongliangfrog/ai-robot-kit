"""学习型技能执行（能力盘点 §不具备 2：ACT / SmolVLA 只写了接口）。

把训练好的策略（`emb_core.interfaces.Policy`：LeRobot ACT / SmolVLA、ONNX `RuntimePolicy`、远程推理）
作为一个**技能**接进主链路，并且不牺牲可靠性：

    LearnedSkill.execute(args)
      ① 策略注册表选版本（`PolicyRegistry.choose`：稳定版 / 灰度版，按任务 id 确定性分流）
      ② 前置条件：到位、手空、目标可见（与解析技能相同）
      ③ 控制循环执行策略（同一安全链；首次上线版本自动降速 `speed_scale`）
      ④ 成功判据：本体感觉（夹爪被物体撑开）+ 可选视觉复核；超时 / 安全停止 = 失败
      ⑤ 上报注册表（线上成功率 → 全量或自动回滚）
      ⑥ 失败且配置了 `fallback` → 调解析技能（`ManipulationSkills.pick`）兜底，结果标记 `fallback`

这让"学出来的操作"可以**灰度上线**：新模型只接 10% 任务，线上成功率显著低于基线就自动回滚，
失败时解析技能兜底，用户不会因为换模型而体验变差。

策略工厂 `policy_factory(version) -> Policy` 由应用层提供（按 `PolicyVersion.artifact` 加载模型），
本模块不 import torch / onnxruntime。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from emb_core.interfaces import Policy, SkillResult, SkillStatus
from emb_core.types import Observation
from emb_skills.loop import ControlLoop, LoopConfig, StepVerdict


@dataclass(frozen=True)
class LearnedSkillConfig:
    timeout_s: float = 25.0
    settle_s: float = 0.5
    canary_speed_scale: float = 0.5  # 灰度版本执行时的安全链降速
    success_hold_s: float = 0.6  # 成功判据需要持续满足的时间


@dataclass
class LearnedSkill:
    """一个技能（如 pick）的学习型实现。"""

    skill: str
    robot: Any
    safety: Mapping[str, Any]
    clock: Any
    loop: LoopConfig
    registry: Any  # emb_policies.policy_registry.PolicyRegistry
    policy_factory: Callable[[Any], Policy]  # PolicyVersion → Policy（缓存由工厂负责）
    success: Callable[[Observation], bool]  # 成功判据（例如 holding_check）
    fallback: Callable[[Mapping[str, Any]], SkillResult] | None = None
    config: LearnedSkillConfig = field(default_factory=LearnedSkillConfig)
    task_key: Callable[[], str] = field(default=lambda: str(time.time_ns()))
    arm: str = ""  # 策略控制的手臂（成功后由上层登记 holding）
    stats: dict[str, int] = field(default_factory=dict)

    def _count(self, k: str) -> None:
        self.stats[k] = self.stats.get(k, 0) + 1

    def _set_speed(self, scale: float) -> list[tuple[Any, float]]:
        """灰度版本降速（安全链的 `canary` 来源）；返回需要恢复的链。恢复 = 该来源回到 1.0，不影响其他来源。"""
        old = []
        for ch in self.safety.values():
            if hasattr(ch, "set_speed_scale"):
                ch.set_speed_scale(scale, source="canary")
                old.append((ch, 1.0))
        return old

    def _run_policy(self, policy: Policy) -> SkillResult:
        c = self.config
        cfg = LoopConfig(
            control_hz=self.loop.control_hz,
            policy_period_s=self.loop.policy_period_s,
            timeout_s=c.timeout_s,
            executor_mode=self.loop.executor_mode,
            max_action_age_s=self.loop.max_action_age_s,
        )
        since: list[float | None] = [None]

        def step_hook(obs: Observation, _: int) -> StepVerdict | None:
            if self.success(obs):
                t0 = obs.stamp_s if since[0] is None else since[0]
                since[0] = t0
                if obs.stamp_s - t0 >= c.success_hold_s:
                    return StepVerdict(SkillStatus.SUCCEEDED, "policy_success")
            else:
                since[0] = None
            return None

        policy.reset()
        r = ControlLoop(self.robot, policy, dict(self.safety), self.clock, cfg).run(
            step_hook=step_hook
        )
        return SkillResult(r.status, r.reason, r.duration_s)

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        v = self.registry.choose(self.skill, self.task_key())
        if v is None:
            self._count("no_policy")
            return (
                self.fallback(args)
                if self.fallback
                else SkillResult(SkillStatus.FAILED, "no_policy")
            )
        try:
            policy = self.policy_factory(v)
        except Exception as exc:  # 模型加载失败：不上报为策略失败，直接兜底
            self._count("load_failed")
            if self.fallback is not None:
                r = self.fallback(args)
                return SkillResult(
                    r.status,
                    r.reason,
                    r.duration_s,
                    {**dict(r.info), "fallback": f"load_failed: {exc}"},
                )
            return SkillResult(SkillStatus.FAILED, f"policy_load_failed: {exc}")
        restore = self._set_speed(self.config.canary_speed_scale) if v.stage == "canary" else []
        try:
            r = self._run_policy(policy)
        finally:
            for ch, s in restore:
                ch.set_speed_scale(s, source="canary")
        # 安全停止不算策略好坏（可能是人碰了急停）；其余结果上报
        if r.status is not SkillStatus.ABORTED:
            stage = self.registry.report(self.skill, v.version, r.ok)
            if stage == "rolled_back":
                self._count("rolled_back")
        info = {"policy_version": v.version, "policy_stage": v.stage}
        if r.ok:
            self._count("policy_ok")
            return SkillResult(r.status, r.reason, r.duration_s, info)
        self._count("policy_fail")
        if r.status is SkillStatus.ABORTED or self.fallback is None:
            return SkillResult(r.status, r.reason, r.duration_s, info)
        fb = self.fallback(args)
        self._count("fallback_ok" if fb.ok else "fallback_fail")
        return SkillResult(
            fb.status,
            fb.reason,
            r.duration_s + fb.duration_s,
            {**info, **dict(fb.info), "fallback": r.reason},
        )
