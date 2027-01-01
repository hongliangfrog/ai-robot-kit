"""底盘安全过滤（方案 6.4.5：限速 ≤ 0.3 m/s、急停、低电量自动停止）。

与机械臂安全链语义一致：
- 超速 / 超加速度：裁剪，CLAMPED，原因 `base_speed` / `base_accel`；
- 低电量（`battery_v` 低于阈值）、外部急停：输出零速度，ESTOP 并锁存，原因 `base_battery` / `base_estop`；
- 锁存只能 `reset()` 解除。

`filter(cmd, battery_v=None, now_s=...)`：`battery_v` 为 None 且 `require_battery=True` 时同样急停
（真机上"没有电量数据"不能当作"电量正常"）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from emb_core.errors import ConfigError
from emb_core.interfaces import SafetyLevel
from emb_core.log import get_logger
from emb_core.types import BaseVelocity

_log = get_logger(__name__)


@dataclass(frozen=True)
class BaseSafetyDecision:
    level: SafetyLevel
    command: BaseVelocity
    reasons: tuple[str, ...] = ()


@dataclass
class BaseSafetyStats:
    calls: int = 0
    clamped: int = 0
    estops: int = 0
    reasons: dict[str, int] = field(default_factory=dict)


class BaseSafetyFilter:
    """底盘速度指令安全过滤（有状态：加速度限制需要上一次输出，急停锁存）。"""

    def __init__(
        self,
        max_linear_m_s: float = 0.3,
        max_angular_rad_s: float = 1.0,
        max_linear_accel_m_s2: float = 0.5,
        max_angular_accel_rad_s2: float = 2.0,
        min_battery_v: float | None = None,
        require_battery: bool = False,
    ) -> None:
        for name, v in (
            ("max_linear_m_s", max_linear_m_s),
            ("max_angular_rad_s", max_angular_rad_s),
            ("max_linear_accel_m_s2", max_linear_accel_m_s2),
            ("max_angular_accel_rad_s2", max_angular_accel_rad_s2),
        ):
            if not (v > 0 and math.isfinite(v)):
                raise ConfigError(f"{name} 必须为正：{v}")
        if require_battery and min_battery_v is None:
            raise ConfigError("require_battery=True 时必须设置 min_battery_v")
        self.vmax = float(max_linear_m_s)
        self.wmax = float(max_angular_rad_s)
        self.amax = float(max_linear_accel_m_s2)
        self.alpha_max = float(max_angular_accel_rad_s2)
        self.min_battery_v = None if min_battery_v is None else float(min_battery_v)
        self.require_battery = bool(require_battery)
        self._last = BaseVelocity()
        self._last_s: float | None = None
        self._latched = False
        self._latch_reasons: tuple[str, ...] = ()
        self.stats = BaseSafetyStats()

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> BaseSafetyFilter:
        try:
            return BaseSafetyFilter(**dict(d))
        except TypeError as exc:
            raise ConfigError(f"底盘安全配置字段错误：{exc}") from exc

    @property
    def latched(self) -> bool:
        return self._latched

    @property
    def latch_reasons(self) -> tuple[str, ...]:
        return self._latch_reasons

    def reset(self) -> None:
        if self._latched:
            _log.warning("底盘安全锁存被解除", extra={"fields": {"reasons": self._latch_reasons}})
        self._latched = False
        self._latch_reasons = ()
        self._last = BaseVelocity()
        self._last_s = None

    def trigger_estop(self, reason: str = "base_estop") -> None:
        """外部急停（软件急停、碰撞检测等）。"""
        self._latched = True
        self._latch_reasons = (reason,)

    def _record(self, d: BaseSafetyDecision) -> BaseSafetyDecision:
        self.stats.calls += 1
        if d.level is SafetyLevel.CLAMPED:
            self.stats.clamped += 1
        elif d.level is SafetyLevel.ESTOP:
            self.stats.estops += 1
        for r in d.reasons:
            self.stats.reasons[r] = self.stats.reasons.get(r, 0) + 1
        return d

    def _stop(self, stamp_s: float, reasons: tuple[str, ...]) -> BaseSafetyDecision:
        self._latched = True
        self._latch_reasons = reasons
        self._last = BaseVelocity(stamp_s=stamp_s)
        self._last_s = stamp_s
        return self._record(
            BaseSafetyDecision(SafetyLevel.ESTOP, BaseVelocity(stamp_s=stamp_s), reasons)
        )

    def filter(self, cmd: BaseVelocity, battery_v: float | None = None) -> BaseSafetyDecision:
        now = cmd.stamp_s
        if self._latched:
            return self._record(
                BaseSafetyDecision(SafetyLevel.ESTOP, BaseVelocity(stamp_s=now), ("latched",))
            )
        if self.min_battery_v is not None:
            if battery_v is None and self.require_battery:
                return self._stop(now, ("base_battery_missing",))
            if battery_v is not None and battery_v < self.min_battery_v:
                _log.error("底盘低电量停车", extra={"fields": {"battery_v": battery_v}})
                return self._stop(now, ("base_battery",))
        reasons: list[str] = []
        vx, vy, wz = cmd.vx_m_s, cmd.vy_m_s, cmd.wz_rad_s
        lin = math.hypot(vx, vy)
        if lin > self.vmax:
            s = self.vmax / lin
            vx, vy = vx * s, vy * s
            reasons.append("base_speed")
        if abs(wz) > self.wmax:
            wz = math.copysign(self.wmax, wz)
            reasons.append("base_speed")
        if self._last_s is not None:
            dt = max(1e-6, now - self._last_s)
            dvx, dvy = vx - self._last.vx_m_s, vy - self._last.vy_m_s
            dv = math.hypot(dvx, dvy)
            if dv > self.amax * dt:
                s = self.amax * dt / dv
                vx, vy = self._last.vx_m_s + dvx * s, self._last.vy_m_s + dvy * s
                reasons.append("base_accel")
            dw = wz - self._last.wz_rad_s
            if abs(dw) > self.alpha_max * dt:
                wz = self._last.wz_rad_s + math.copysign(self.alpha_max * dt, dw)
                reasons.append("base_accel")
        out = BaseVelocity(vx, vy, wz, now)
        self._last, self._last_s = out, now
        level = SafetyLevel.CLAMPED if reasons else SafetyLevel.OK
        return self._record(BaseSafetyDecision(level, out, tuple(dict.fromkeys(reasons))))


class SafeBase:
    """把 `Base` 包一层安全过滤：所有 `send_velocity` 都经过 `BaseSafetyFilter`。

    实现 `Base` 接口，技能层（`BaseMoveSkill`、导航）拿到的就是它，不能绕过安全过滤。
    `battery_reader()` 可选：返回当前电池电压。
    """

    def __init__(self, base: Any, safety: BaseSafetyFilter, battery_reader: Any = None) -> None:
        self._base = base
        self.safety = safety
        self._battery = battery_reader
        self.name = getattr(base, "name", "base")

    @property
    def is_connected(self) -> bool:
        return bool(self._base.is_connected)

    @property
    def inner(self) -> Any:
        return self._base

    def connect(self) -> None:
        self._base.connect()

    def disconnect(self) -> None:
        self._base.disconnect()

    def read_state(self) -> Any:
        return self._base.read_state()

    def send_velocity(self, cmd: BaseVelocity) -> None:
        battery = self._battery() if callable(self._battery) else None
        d = self.safety.filter(cmd, battery)
        if d.level is SafetyLevel.ESTOP:
            self._base.stop()
            return
        self._base.send_velocity(d.command)

    def stop(self) -> None:
        self._base.stop()

    def __getattr__(self, item: str) -> Any:
        # 仿真辅助方法（reset_pose 等）透传
        return getattr(self._base, item)
