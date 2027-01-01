"""执行监控（差距 §2 任务执行）：计划执行中持续检查"世界还和计划假设的一样吗"。

行为树只在技能返回失败后才恢复；顶级系统在**失败之前**就发现问题：
- **前置条件**：每一步开始前检查（要抓的物体还在不在、手是不是空的、要放的容器还在不在）；
- **步骤超时**：每类技能有预期时长上限（导航按路径长度估计），超过即判定异常；
- **进度看门狗**：长时间没有任何进展事件（位姿变化、手臂运动）→ 卡住；
- 违反时给出**建议动作**：`replan`（世界变了，重新落地编译）/ `retry` / `abort`（安全相关），由上层决定。

本模块只依赖数据（快照字典、时间），不依赖具体技能实现。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from emb_core.interfaces import PlanStep

Snapshot = Sequence[Mapping[str, Any]]


@dataclass(frozen=True)
class Violation:
    step: int
    skill: str
    kind: str  # precondition / timeout / stalled
    detail: str
    action: str  # replan / retry / abort


@dataclass(frozen=True)
class MonitorConfig:
    timeouts_s: Mapping[str, float] = field(
        default_factory=lambda: {
            "navigate_to": 120.0,
            "pick_object": 45.0,
            "place_on": 45.0,
            "look_at": 90.0,
            "handover": 30.0,
            "put_back": 120.0,
            "go_home": 120.0,
            "pick_bimanual": 60.0,
            "open_part": 60.0,
            "press_button": 30.0,
        }
    )
    nav_speed_m_s: float = 0.15  # 导航按路径长度估计超时：距离 / 速度 × 2 + 20 s
    stall_s: float = 20.0


class ExecutionMonitor:
    def __init__(
        self, config: MonitorConfig | None = None, clock: Callable[[], float] | None = None
    ) -> None:
        import time

        self.config = config or MonitorConfig()
        self.clock = clock or time.monotonic
        self.violations: list[Violation] = []
        self._step = -1
        self._skill = ""
        self._t0 = 0.0
        self._budget = 0.0
        self._last_progress = 0.0

    # ---------------------------------------------------------------- 前置条件

    @staticmethod
    def preconditions(
        step: PlanStep, objects: Snapshot, holding: str | None, surfaces: Sequence[str]
    ) -> str | None:
        """返回违反描述；满足时返回 None。"""
        ids = {str(o["id"]): o for o in objects}
        a = dict(step.args)
        if step.skill == "pick_object":
            if holding is not None:
                return f"手里已经拿着 {holding}"
            oid = str(a.get("object_id", ""))
            if oid not in ids:
                return f"要抓的 {oid} 不在世界模型里（可能被拿走了）"
            if ids[oid].get("held_by"):
                return f"{oid} 正在被拿着"
        elif step.skill in ("place_on", "handover"):
            if holding is None:
                return "手里没有东西"
            near = str(a.get("near", "") or "")
            if near and near not in ids:
                return f"要放进的容器 {near} 不见了"
            sid = str(a.get("surface", "") or "")
            if step.skill == "place_on" and sid and sid not in surfaces:
                return f"不认识台面 {sid}"
        elif step.skill == "look_at":
            sid = str(a.get("surface", ""))
            if sid not in surfaces:
                return f"不认识台面 {sid}"
        elif step.skill == "pick_bimanual":
            if holding is not None:
                return f"手里已经拿着 {holding}"
            oid = str(a.get("object_id", ""))
            if oid not in ids:
                return f"要搬的 {oid} 不在世界模型里（可能被拿走了）"
        elif step.skill in ("open_part", "press_button"):
            if holding is not None:
                return f"手里拿着 {holding}，腾不出手"
        return None

    def check_step(
        self,
        i: int,
        step: PlanStep,
        objects: Snapshot,
        holding: str | None,
        surfaces: Sequence[str],
    ) -> Violation | None:
        why = self.preconditions(step, objects, holding, surfaces)
        if why is None:
            return None
        action = "replan" if step.skill in ("pick_object", "place_on") else "abort"
        v = Violation(i, step.skill, "precondition", why, action)
        self.violations.append(v)
        return v

    # ---------------------------------------------------------------- 时间

    def start(self, i: int, step: PlanStep, path_length_m: float | None = None) -> None:
        c = self.config
        now = self.clock()
        self._step, self._skill, self._t0, self._last_progress = i, step.skill, now, now
        budget = float(c.timeouts_s.get(step.skill, 60.0))
        if step.skill == "navigate_to" and path_length_m is not None:
            budget = min(budget, 2.0 * path_length_m / max(c.nav_speed_m_s, 1e-3) + 20.0)
        self._budget = budget

    def progress(self) -> None:
        """有进展（位姿变化、手臂到达路点、感知到新物体）时调用。"""
        self._last_progress = self.clock()

    def poll(self) -> Violation | None:
        """周期调用（例如 1 Hz）：检查超时与卡住。"""
        if self._step < 0:
            return None
        now = self.clock()
        if now - self._t0 > self._budget:
            v = Violation(
                self._step,
                self._skill,
                "timeout",
                f"{self._skill} 用时 {now - self._t0:.0f} s 超过预期 {self._budget:.0f} s",
                "retry",
            )
        elif now - self._last_progress > self.config.stall_s:
            v = Violation(
                self._step,
                self._skill,
                "stalled",
                f"{now - self._last_progress:.0f} s 没有进展",
                "retry",
            )
        else:
            return None
        self.violations.append(v)
        self._step = -1
        return v

    def finish(self) -> float:
        dt = self.clock() - self._t0
        self._step = -1
        return dt
