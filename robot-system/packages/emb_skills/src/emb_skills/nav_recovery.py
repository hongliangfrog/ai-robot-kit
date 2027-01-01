"""导航恢复行为（产业级清单 1.5，Nav2 recovery server 的顺序）。

导航失败（局部规划无解 / 长时间无进展 / 全局规划失败）时按顺序尝试，每一步之后重新规划：

1. `clear_local`：清除局部代价地图的动态障碍（可能是残影：人走了但标记还在）；
2. `wait`：原地等待 `wait_s`（人可能会让开）；
3. `spin`：原地转一圈（刷新 360° 激光，清掉后方残影；转动时检查周围净空）；
4. `back_up`：后退 `backup_m`（后方净空足够才做）；
5. `clear_global`：清除全局代价地图的动态层 + 重定位；
6. 全部失败 → 报告 `blocked`（交给用户：清理通道 / 远程接管）。

每种恢复有次数上限（同一次导航内），防止来回做无用功。动作由注入的函数执行（与底盘解耦，便于测试）。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

Action = Callable[[], bool]  # 返回动作本身是否执行成功（不代表问题解决）


@dataclass
class RecoveryPolicy:
    actions: Mapping[str, Action]
    order: tuple[str, ...] = ("clear_local", "wait", "spin", "back_up", "clear_global")
    max_per_nav: Mapping[str, int] = field(
        default_factory=lambda: {
            "clear_local": 2,
            "wait": 2,
            "spin": 1,
            "back_up": 2,
            "clear_global": 1,
        }
    )
    used: dict[str, int] = field(default_factory=dict)
    log: list[tuple[str, bool]] = field(default_factory=list)

    def reset(self) -> None:
        self.used.clear()
        self.log.clear()

    def next(self) -> str | None:
        for name in self.order:
            if name in self.actions and self.used.get(name, 0) < self.max_per_nav.get(name, 1):
                return name
        return None

    def recover(self, replan_ok: Callable[[], bool]) -> tuple[bool, list[tuple[str, bool]]]:
        """依次执行恢复直到重新规划成功或恢复用尽。返回 (是否恢复, 执行记录)。"""
        while True:
            name = self.next()
            if name is None:
                return False, list(self.log)
            self.used[name] = self.used.get(name, 0) + 1
            ok = bool(self.actions[name]())
            self.log.append((name, ok))
            if ok and replan_ok():
                return True, list(self.log)
