"""多路点跟随（控制导航待办 P6，Nav2 WaypointFollower / NavigateThroughPoses）。

    wf = WaypointFollower(navigator, WaypointConfig(stop_on_failure=False))
    rep = wf.run([Pose2D(...), Pose2D(...)], tasks={1: lambda: take_photo()})

- 逐点 `go_to`；每点到达后执行该点的任务回调（巡检拍照、等待、播报），回调返回 False 视为该点失败；
- 失败策略：`stop_on_failure=True` 立即停止；否则记录后继续下一个点（巡检常用）；
- 每点重试 `retries` 次（导航失败时）；
- 取消：`cancel()` 在下一个点之前生效（当前点由导航器自身的取消机制负责）；
- 报告：每点状态、耗时、导航结果原因；`missed` 为失败点序号。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from emb_core.interfaces import SkillStatus
from emb_core.types import Pose2D


@dataclass(frozen=True)
class WaypointConfig:
    stop_on_failure: bool = True
    retries: int = 0


@dataclass
class WaypointReport:
    results: list[dict[str, Any]] = field(default_factory=list)
    missed: list[int] = field(default_factory=list)
    cancelled: bool = False

    @property
    def success(self) -> bool:
        return not self.missed and not self.cancelled and bool(self.results)


class WaypointFollower:
    def __init__(
        self,
        navigator: Any,
        config: WaypointConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.nav = navigator
        self.config = config or WaypointConfig()
        self._cancel = False
        self._clock = clock or (lambda: float(navigator.clock.now_s()))

    def cancel(self) -> None:
        self._cancel = True

    def run(
        self, poses: Sequence[Pose2D], tasks: Mapping[int, Callable[[], bool]] | None = None
    ) -> WaypointReport:
        c = self.config
        rep = WaypointReport()
        self._cancel = False
        for i, goal in enumerate(poses):
            if self._cancel:
                rep.cancelled = True
                break
            t0 = self._clock()
            reason, ok = "", False
            for _attempt in range(c.retries + 1):
                r = self.nav.go_to(goal)
                reason = r.reason
                ok = r.status is SkillStatus.SUCCEEDED
                if ok or self._cancel:
                    break
            task_ok = True
            if ok and tasks and i in tasks:
                try:
                    task_ok = bool(tasks[i]())
                except Exception as exc:
                    task_ok, reason = False, f"task_error: {exc}"
                if not task_ok and not reason.startswith("task_error"):
                    reason = "task_failed"
            done = ok and task_ok
            rep.results.append(
                {
                    "index": i,
                    "ok": done,
                    "reason": reason,
                    "duration_s": round(self._clock() - t0, 3),
                }
            )
            if not done:
                rep.missed.append(i)
                if c.stop_on_failure:
                    break
        return rep
