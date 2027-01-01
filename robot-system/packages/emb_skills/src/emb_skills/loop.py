"""控制循环：观测 → 策略（按周期）→ 动作块执行器 → 安全链 → 下发。

这是仿真、真机、遥操作、评测共用的唯一执行路径（docs/architecture.md 第 3 节）。

每个控制周期：
1. 读观测；由 `obs_hook` 追加任务特征（如目标）。
2. 到了策略周期就调用策略，把动作块推给执行器；记录推理耗时（真实耗时）。
3. 执行器给出当前时刻的目标（拼接向量），按机械臂切分。
4. 每个机械臂的指令经过**该机械臂的安全链**后下发。
5. 由 `step_hook` 判断是否结束（成功 / 失败），否则继续到超时。

任何一个安全链 ESTOP：给所有机械臂下发保持指令，循环以 `ABORTED` 结束。
设备异常、数据异常或 Ctrl-C：尽力给所有机械臂下发保持指令后重新抛出。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.clock import Clock, RateTimer
from emb_core.errors import ConfigError, HardwareError, ValidationError
from emb_core.interfaces import Policy, Robot, SafetyLevel, SkillStatus
from emb_core.log import get_logger
from emb_core.types import JointCommand, Observation, qualified_joint_names
from emb_policies.executor import ChunkExecutor
from emb_safety.chain import SafetyChain
from emb_safety.filters import hold_command

_log = get_logger(__name__)

ObsHook = Callable[[Observation], Observation]
StepHook = Callable[[Observation, int], "StepVerdict | None"]
RecordHook = Callable[[Observation, Mapping[str, JointCommand]], None]


@dataclass(frozen=True)
class StepVerdict:
    """`step_hook` 的返回值：结束循环并给出结果。"""

    status: SkillStatus
    reason: str = ""


@dataclass(frozen=True)
class LoopConfig:
    control_hz: float = 30.0
    policy_period_s: float = 0.2
    timeout_s: float = 10.0
    executor_mode: str = "latest"
    ensemble_k: float = 0.01
    # 当前时刻超出最新动作块终点多久就中止（例如远程推理返回了过期结果）。
    # 在此之前执行器保持最后一个动作。
    max_action_age_s: float = 0.5

    def __post_init__(self) -> None:
        if self.control_hz <= 0 or self.policy_period_s <= 0 or self.timeout_s <= 0:
            raise ConfigError("control_hz、policy_period_s、timeout_s 必须为正")
        if self.max_action_age_s <= 0:
            raise ConfigError("max_action_age_s 必须为正")

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> LoopConfig:
        known = {f for f in LoopConfig.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ConfigError(f"loop 配置含未知字段：{sorted(unknown)}")
        return LoopConfig(**dict(d))


@dataclass
class LoopResult:
    status: SkillStatus
    reason: str
    steps: int
    duration_s: float
    inference_latencies_s: list[float] = field(default_factory=list)
    safety_clamped: int = 0
    safety_estops: int = 0
    safety_reasons: dict[str, int] = field(default_factory=dict)
    timer_overruns: int = 0
    last_observation: Observation | None = None


class ControlLoop:
    """单线程同步控制循环。"""

    def __init__(
        self,
        robot: Robot,
        policy: Policy,
        safety: Mapping[str, SafetyChain],
        clock: Clock,
        config: LoopConfig,
    ) -> None:
        missing = set(robot.arms) - set(safety)
        if missing:
            raise ConfigError(f"机械臂 {sorted(missing)} 没有配置安全链；所有指令必须经过安全链")
        self.robot = robot
        self.policy = policy
        self.safety = dict(safety)
        self.clock = clock
        self.config = config
        self._slices = self._build_slices(robot, policy)

    @staticmethod
    def _build_slices(robot: Robot, policy: Policy) -> dict[str, np.ndarray]:
        names = policy.spec.action_names
        index = {n: i for i, n in enumerate(names)}
        slices: dict[str, np.ndarray] = {}
        for arm_name, arm in robot.arms.items():
            wanted = qualified_joint_names(arm_name, arm.joint_names)
            if all(w in index for w in wanted):
                slices[arm_name] = np.array([index[w] for w in wanted], dtype=np.int64)
            elif any(w in index for w in wanted):
                raise ValidationError(f"策略只控制了机械臂 {arm_name} 的部分关节")
        if not slices:
            raise ValidationError(f"策略动作 {names} 与机器人关节 {robot.action_names} 没有对应")
        return slices

    def _hold_all(self, obs: Observation | None) -> None:
        for arm_name in self.robot.arms:
            try:
                state = (
                    obs.joints[arm_name]
                    if obs is not None
                    else self.robot.arms[arm_name].read_state()
                )
                self.robot.send_arm_command(arm_name, hold_command(state, self.clock.now_s()))
            except Exception:  # 急停路径上尽力而为，不能再抛出掩盖原始异常
                _log.exception("下发保持指令失败", extra={"fields": {"arm": arm_name}})

    def run(
        self,
        obs_hook: ObsHook | None = None,
        step_hook: StepHook | None = None,
        record_hook: RecordHook | None = None,
    ) -> LoopResult:
        cfg = self.config
        executor = ChunkExecutor(cfg.executor_mode, cfg.ensemble_k)
        timer = RateTimer(self.clock, cfg.control_hz)
        self.policy.reset()
        t_start = self.clock.now_s()
        next_policy_s = t_start
        latencies: list[float] = []
        steps = 0
        obs: Observation | None = None
        status, reason = SkillStatus.FAILED, "timeout"
        chains = self.safety
        before = {
            k: (c.stats.clamped, c.stats.estops, dict(c.stats.reasons)) for k, c in chains.items()
        }
        try:
            while True:
                obs = self.robot.read_observation()
                if obs_hook is not None:
                    obs = obs_hook(obs)
                now = self.clock.now_s()
                if now - t_start >= cfg.timeout_s:
                    break
                if now >= next_policy_s or not executor.has_action:
                    t0 = time.perf_counter()
                    executor.push(self.policy.act(obs))
                    latencies.append(time.perf_counter() - t0)
                    next_policy_s = now + cfg.policy_period_s
                if executor.age_s(now) > cfg.max_action_age_s:
                    status, reason = SkillStatus.ABORTED, "stale_action"
                    self._hold_all(obs)
                    break
                target = executor.action_at(now)
                sent: dict[str, JointCommand] = {}
                estop = False
                for arm_name, idx in self._slices.items():
                    state = obs.joints[arm_name]
                    decision = chains[arm_name].filter(
                        JointCommand(position_rad=target[idx], stamp_s=now), state
                    )
                    self.robot.send_arm_command(arm_name, decision.command)
                    sent[arm_name] = decision.command
                    estop = estop or decision.level is SafetyLevel.ESTOP
                if record_hook is not None:
                    record_hook(obs, sent)
                steps += 1
                if estop:
                    status = SkillStatus.ABORTED
                    reason = "safety_estop:" + ",".join(
                        r for c in chains.values() for r in c.latch_reasons
                    )
                    self._hold_all(obs)
                    break
                if step_hook is not None:
                    verdict = step_hook(obs, steps)
                    if verdict is not None:
                        status, reason = verdict.status, verdict.reason
                        break
                timer.sleep()
        except (HardwareError, ValidationError, KeyboardInterrupt):
            # 设备异常、数据异常、人工中断（Ctrl-C）：先让所有机械臂保持，再向上抛
            self._hold_all(obs)
            raise
        clamped = sum(c.stats.clamped - before[k][0] for k, c in chains.items())
        estops = sum(c.stats.estops - before[k][1] for k, c in chains.items())
        reasons: dict[str, int] = {}
        for k, c in chains.items():
            for r, n in c.stats.reasons.items():
                delta = n - before[k][2].get(r, 0)
                if delta:
                    reasons[r] = reasons.get(r, 0) + delta
        return LoopResult(
            status=status,
            reason=reason,
            steps=steps,
            duration_s=self.clock.now_s() - t_start,
            inference_latencies_s=latencies,
            safety_clamped=clamped,
            safety_estops=estops,
            safety_reasons=reasons,
            timer_overruns=timer.stats.overruns,
            last_observation=obs,
        )
