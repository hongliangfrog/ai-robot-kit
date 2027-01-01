"""服务等级目标与告警（差距 G10）：成功率、每百任务人工干预、平均无故障时间（MTBF）。

顶级机器人公司对外承诺与内部考核都看这几个数。本模块在机器人本机滑动窗口计算，越线时产生告警事件
（由服务写入事件流 / 推送给机队），并提供 `/status` 里的 `slo` 字段。

- **任务成功率**：最近 `window` 个已结束任务中成功的比例（追问后等待回答的不计入）；
- **人工干预**：失败后人工处理（复位、接管、急停）的次数 / 每 100 个任务；
- **MTBF**：累计运行时间 / 故障（进入 FAULT）次数。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SloTargets:
    success_rate: float = 0.85
    interventions_per_100: float = 10.0
    mtbf_h: float = 4.0
    window: int = 50
    min_tasks: int = 10  # 任务太少时不告警（统计不可靠）


@dataclass
class SloTracker:
    targets: SloTargets = field(default_factory=SloTargets)
    clock: Any = time.time
    results: deque[bool] = field(default_factory=lambda: deque(maxlen=50))
    tasks_total: int = 0
    interventions: int = 0
    faults: int = 0
    start_s: float = -1.0
    _alerting: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.results = deque(maxlen=self.targets.window)
        if self.start_s < 0:
            self.start_s = float(self.clock())

    def task_finished(self, ok: bool) -> None:
        self.results.append(bool(ok))
        self.tasks_total += 1

    def intervention(self) -> None:
        self.interventions += 1

    def fault(self) -> None:
        self.faults += 1

    def snapshot(self) -> dict[str, Any]:
        n = len(self.results)
        rate = sum(self.results) / n if n else None
        per100 = 100.0 * self.interventions / self.tasks_total if self.tasks_total else None
        up_h = (float(self.clock()) - self.start_s) / 3600.0
        mtbf = up_h / self.faults if self.faults else None
        return {
            "success_rate": None if rate is None else round(rate, 3),
            "window": n,
            "interventions_per_100": None if per100 is None else round(per100, 1),
            "mtbf_h": None if mtbf is None else round(mtbf, 2),
            "uptime_h": round(up_h, 2),
            "faults": self.faults,
            "tasks_total": self.tasks_total,
        }

    def check(self) -> list[dict[str, Any]]:
        """返回新产生的告警（同一类告警持续期间只报一次；恢复后再越线会再报）。"""
        t = self.targets
        s = self.snapshot()
        now: dict[str, str] = {}
        if (
            s["window"] >= t.min_tasks
            and s["success_rate"] is not None
            and s["success_rate"] < t.success_rate
        ):
            now["success_rate"] = (
                f"最近 {s['window']} 个任务成功率 {s['success_rate']:.0%} < 目标 {t.success_rate:.0%}"
            )
        if (
            self.tasks_total >= t.min_tasks
            and s["interventions_per_100"] is not None
            and s["interventions_per_100"] > t.interventions_per_100
        ):
            now["interventions"] = (
                f"每百任务人工干预 {s['interventions_per_100']} > 目标 {t.interventions_per_100}"
            )
        if s["mtbf_h"] is not None and self.faults >= 2 and s["mtbf_h"] < t.mtbf_h:
            now["mtbf"] = f"平均无故障时间 {s['mtbf_h']} h < 目标 {t.mtbf_h} h"
        new = [{"slo": k, "message": v} for k, v in now.items() if k not in self._alerting]
        self._alerting = set(now)
        return new
