"""真机评测任务：人工复位、人工判定（ADR-0012，方案第 9 节落地指标）。

流程（每次试验）：
1. `reset`：提示操作者按条件摆放物体、确认现场安全；机械臂回初始位形（经安全链的关节运动由调用方完成，
   这里只在提示中说明）；操作者确认后开始计时。
2. 运行中：操作者随时可以用软件急停（`emb_apps.estop`）中止；本任务不读取任何物体真值。
3. 结束（超时或操作者按键）：操作者输入结果 `s` 成功 / `f` 失败 / `i` 人工干预（附原因）。

交互通过注入的 `prompt(msg) -> str` 完成，测试中用脚本化输入；终端默认用 `input`。
结果写进 `trial_info`：`judgement`、`intervention_reason`、`operator_note`，汇总为人工干预率。
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from emb_core.errors import ConfigError
from emb_core.interfaces import Robot, SkillStatus
from emb_core.types import Observation, as_vector
from emb_skills.loop import StepVerdict

Prompt = Callable[[str], str]

INTERVENTION_REASONS = ("collision_risk", "stuck", "wrong_object", "hardware", "other")


class HumanJudgedTask:
    """人工复位 + 人工判定的真机任务。

    `early_stop_key`：运行中操作者输入该键（后台线程读取）结束本次试验，然后判定。
    """

    def __init__(
        self,
        instruction: str,
        target_xyz_m: Sequence[float] | None = None,
        early_stop: bool = True,
        name: str = "human_judged",
        prompt: Prompt | None = None,
    ) -> None:
        if not instruction:
            raise ConfigError("真机任务需要 instruction（语言指令）")
        self.name = name
        self.instruction = instruction
        self._target = None if target_xyz_m is None else as_vector(target_xyz_m, "target_xyz_m", 3)
        self._prompt: Prompt = prompt or input
        self._early_stop = bool(early_stop)
        self._stop_event = threading.Event()
        self._listener: threading.Thread | None = None
        self._info: dict[str, Any] = {}
        self._judged: StepVerdict | None = None

    def reset(self, robot: Robot, rng: np.random.Generator, params: Mapping[str, Any]) -> None:
        setup = ", ".join(f"{k}={v}" for k, v in params.items()) or "默认布置"
        self._prompt(f"[复位] 条件：{setup}。按布置摆好物体，确认工作区无人、手放急停后回车开始：")
        self._stop_event.clear()
        self._judged = None
        self._info = {"condition_params": dict(params)}
        if self._early_stop:
            self._listener = threading.Thread(
                target=self._listen, name="human-task-stop", daemon=True
            )
            self._listener.start()

    def _listen(self) -> None:
        try:
            self._prompt("[运行中] 回车结束本次试验：")
        except EOFError:
            return
        self._stop_event.set()

    def augment(self, obs: Observation) -> Observation:
        return obs.with_features(target_xyz_m=self._target) if self._target is not None else obs

    def check(self, obs: Observation, elapsed_s: float) -> StepVerdict | None:
        if not self._stop_event.is_set():
            return None
        return self._judge()

    def _judge(self) -> StepVerdict:
        if self._judged is not None:
            return self._judged
        while True:
            ans = self._prompt("[判定] s=成功  f=失败  i=人工干预：").strip().lower()
            if ans in ("s", "f", "i"):
                break
        note = self._prompt("[备注] 失败 / 干预原因（可空）：").strip()
        if ans == "s":
            verdict = StepVerdict(SkillStatus.SUCCEEDED, "human_success")
        elif ans == "f":
            verdict = StepVerdict(SkillStatus.FAILED, "human_failure")
        else:
            reason = note if note in INTERVENTION_REASONS else "other"
            verdict = StepVerdict(SkillStatus.ABORTED, f"intervention:{reason}")
            self._info["intervention_reason"] = reason
        self._info["judgement"] = ans
        self._info["operator_note"] = note
        self._judged = verdict
        return verdict

    def judge_after_timeout(self) -> StepVerdict:
        """控制循环超时结束后由调用方调用，补一次人工判定（超时也可能其实成功了）。"""
        self._stop_event.set()
        return self._judge()

    def trial_info(self) -> Mapping[str, Any]:
        return dict(self._info)
