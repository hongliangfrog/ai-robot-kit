"""停止类别状态机（产业级清单 1.9，IEC 60204-1 §9.2.2 / ISO 10218）。

- **类别 0**（STO，立即断电停止）：硬件急停、安全监督失联 → 切断驱动（底盘下位机 + 舵机扭矩关闭）；
  手臂可能下落 → 只在确认手里没有东西 / 手臂在收拢位时使用，否则用类别 1；
- **类别 1**（受控停止后断电）：先按最大减速度停下（SS1），再断电；急停按钮默认；
- **类别 2**（受控停止保持通电，SS2 / SOS）：停下并保持位置（手臂拿着东西时），用于保护性停止（有人靠近、碰撞检测）。

`StopManager.request(cat, reason)`：取最严格的请求；`release()` 需要人工复位（类别 0 / 1）或条件解除（类别 2 自动恢复）。
执行动作注入：`ramp_down()`（受控减速）、`hold()`（保持位置）、`power_off()`（断驱动）。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

CAT0, CAT1, CAT2 = 0, 1, 2
NONE = 3


@dataclass
class StopManager:
    ramp_down: Callable[[], bool]  # 受控减速到零，返回是否已停
    hold: Callable[[], None]
    power_off: Callable[[], None]
    ss1_timeout_s: float = 1.0  # 类别 1：受控停止超时后强制断电
    clock: Callable[[], float] = time.monotonic
    active: int = NONE
    reasons: list[str] = field(default_factory=list)
    _t0: float = 0.0
    powered: bool = True
    log: list[tuple[float, int, str]] = field(default_factory=list)

    def request(self, cat: int, reason: str) -> int:
        if cat not in (CAT0, CAT1, CAT2):
            raise ValueError("停止类别只能是 0 / 1 / 2")
        self.log.append((self.clock(), cat, reason))
        if cat < self.active:
            self.active, self._t0 = cat, self.clock()
        self.reasons.append(reason)
        self._act()
        return self.active

    def _act(self) -> None:
        if self.active == CAT0:
            self.power_off()
            self.powered = False
        elif self.active == CAT1:
            stopped = self.ramp_down()
            if stopped or self.clock() - self._t0 >= self.ss1_timeout_s:
                self.power_off()
                self.powered = False
        elif self.active == CAT2:
            if self.ramp_down():
                self.hold()

    def tick(self) -> None:
        """周期调用：类别 1 的减速 → 断电过渡、类别 2 的保持。"""
        if self.active != NONE:
            self._act()

    def release(self, manual_reset: bool = False) -> bool:
        """类别 2：条件解除即可恢复；类别 0 / 1：必须人工复位（manual_reset=True），且需重新上电自检。"""
        if self.active == NONE:
            return True
        if self.active in (CAT0, CAT1) and not manual_reset:
            return False
        self.active, self.reasons = NONE, []
        return True

    @property
    def motion_allowed(self) -> bool:
        return self.active == NONE
