"""评测执行器：按协议逐次试验，每次试验走与真机相同的控制循环（ADR-0012）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.clock import Clock
from emb_core.errors import EmbError
from emb_core.interfaces import Policy, Robot, SkillStatus
from emb_core.log import get_logger
from emb_core.types import JointCommand, Observation
from emb_eval.protocol import EvalProtocol, Trial
from emb_eval.tasks import TaskEnv
from emb_safety.chain import SafetyChain
from emb_skills.loop import ControlLoop, LoopConfig, StepVerdict

_log = get_logger(__name__)

TrialCallback = Callable[["TrialResult"], None]
RecordFactory = Callable[
    [Trial], "Callable[[Observation, Mapping[str, JointCommand]], None] | None"
]


@dataclass
class TrialResult:
    """一次试验的结果。"""

    index: int
    condition: str
    repeat: int
    seed: int
    status: str
    reason: str
    duration_s: float
    steps: int
    inference_latencies_s: list[float] = field(default_factory=list)
    safety_clamped: int = 0
    safety_estops: int = 0
    safety_reasons: dict[str, int] = field(default_factory=dict)
    timer_overruns: int = 0
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.status == SkillStatus.SUCCEEDED.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "condition": self.condition,
            "repeat": self.repeat,
            "seed": self.seed,
            "status": self.status,
            "success": self.success,
            "reason": self.reason,
            "duration_s": self.duration_s,
            "steps": self.steps,
            "inference_latencies_s": list(self.inference_latencies_s),
            "safety_clamped": self.safety_clamped,
            "safety_estops": self.safety_estops,
            "safety_reasons": dict(self.safety_reasons),
            "timer_overruns": self.timer_overruns,
            "info": dict(self.info),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> TrialResult:
        return TrialResult(
            index=int(d["index"]),
            condition=str(d["condition"]),
            repeat=int(d.get("repeat", 0)),
            seed=int(d.get("seed", 0)),
            status=str(d["status"]),
            reason=str(d.get("reason", "")),
            duration_s=float(d.get("duration_s", 0.0)),
            steps=int(d.get("steps", 0)),
            inference_latencies_s=[float(x) for x in d.get("inference_latencies_s", [])],
            safety_clamped=int(d.get("safety_clamped", 0)),
            safety_estops=int(d.get("safety_estops", 0)),
            safety_reasons={str(k): int(v) for k, v in dict(d.get("safety_reasons", {})).items()},
            timer_overruns=int(d.get("timer_overruns", 0)),
            info=dict(d.get("info", {})),
        )


@dataclass
class EvalRun:
    """一次评测的全部结果。`stopped_reason` 非空表示提前结束。"""

    results: list[TrialResult]
    planned_trials: int
    stopped_reason: str = ""


class EvalRunner:
    """评测执行器。

    `auto_reset_safety`：试验开始时如果安全链处于锁存状态是否自动解除。
    **只允许在仿真中为 True**；真机上锁存后必须人工确认，评测直接停止。
    """

    def __init__(
        self,
        robot: Robot,
        policy: Policy,
        safety: Mapping[str, SafetyChain],
        task: TaskEnv,
        clock: Clock,
        loop: LoopConfig,
        protocol: EvalProtocol,
        auto_reset_safety: bool = False,
    ) -> None:
        self.robot = robot
        self.policy = policy
        self.safety = dict(safety)
        self.task = task
        self.clock = clock
        self.loop_cfg = loop
        self.protocol = protocol
        self.auto_reset_safety = bool(auto_reset_safety)
        self._loop = ControlLoop(robot, policy, self.safety, clock, loop)

    def run_trial(self, trial: Trial, record_factory: RecordFactory | None = None) -> TrialResult:
        rng = np.random.default_rng(trial.seed)
        self.task.reset(self.robot, rng, trial.condition.params)
        start = [self.clock.now_s()]  # 重试时重新计时（闭包读取可变单元）

        def step_hook(obs: Observation, _: int) -> StepVerdict | None:
            return self.task.check(obs, self.clock.now_s() - start[0])

        record = record_factory(trial) if record_factory is not None else None
        loop = self._loop.run(obs_hook=self.task.augment, step_hook=step_hook, record_hook=record)
        # 恢复型任务（RecoveringTask）：检测到可恢复的失败时，不重置场景直接重试
        should_retry = getattr(self.task, "should_retry", None)
        begin_retry = getattr(self.task, "begin_retry", None)
        while callable(should_retry) and callable(begin_retry) and should_retry(loop.reason):
            begin_retry()
            start[0] = self.clock.now_s()
            loop = self._loop.run(
                obs_hook=self.task.augment, step_hook=step_hook, record_hook=record
            )
        status, reason = loop.status.value, loop.reason
        # 真机人工判定任务：超时结束后仍由操作者判定（可能其实已经完成）
        judge = getattr(self.task, "judge_after_timeout", None)
        if reason == "timeout" and callable(judge):
            verdict = judge()
            status, reason = verdict.status.value, verdict.reason
        return TrialResult(
            index=trial.index,
            condition=trial.condition.name,
            repeat=trial.repeat,
            seed=trial.seed,
            status=status,
            reason=reason,
            duration_s=loop.duration_s,
            steps=loop.steps,
            inference_latencies_s=list(loop.inference_latencies_s),
            safety_clamped=loop.safety_clamped,
            safety_estops=loop.safety_estops,
            safety_reasons=dict(loop.safety_reasons),
            timer_overruns=loop.timer_overruns,
            info=dict(self.task.trial_info()),
        )

    def run(
        self,
        on_trial: TrialCallback | None = None,
        record_factory: RecordFactory | None = None,
    ) -> EvalRun:
        trials = self.protocol.trials()
        results: list[TrialResult] = []
        for trial in trials:
            latched = [name for name, c in self.safety.items() if c.latched]
            if latched:
                if not self.auto_reset_safety:
                    reason = f"safety_latched:{','.join(latched)}（需人工确认后重新开始）"
                    _log.error("安全链锁存，评测停止", extra={"fields": {"arms": latched}})
                    return EvalRun(results, len(trials), reason)
                for name in latched:
                    self.safety[name].reset()
            try:
                result = self.run_trial(trial, record_factory)
            except KeyboardInterrupt:
                # 控制循环已让机械臂保持；保留已完成的试验结果
                _log.warning("评测被人工中断", extra={"fields": {"completed": len(results)}})
                return EvalRun(results, len(trials), "interrupted")
            except EmbError as exc:
                _log.error("评测因异常停止", extra={"fields": {"error": str(exc)}})
                return EvalRun(results, len(trials), f"error:{type(exc).__name__}: {exc}")
            results.append(result)
            _log.info(
                "trial done",
                extra={
                    "fields": {
                        "index": result.index,
                        "condition": result.condition,
                        "status": result.status,
                        "reason": result.reason,
                    }
                },
            )
            if on_trial is not None:
                on_trial(result)
        return EvalRun(results, len(trials))
