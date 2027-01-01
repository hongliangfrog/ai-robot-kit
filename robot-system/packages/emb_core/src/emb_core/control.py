"""控制基础件（产业级清单 1.1）：PID（抗积分饱和、微分滤波、前馈）、一阶低通、速率限制、死区。

工业控制器的通用做法：
- 微分作用在**测量值**上（设定值突变时不产生微分冲击）；
- 微分项一阶滤波（时间常数 `d_filter_s`），抑制噪声放大；
- 抗积分饱和：输出饱和时停止积分（条件积分），并用反算（back-calculation）让积分回退；
- 前馈：`u = PID + kff · 前馈量`（例如速度前馈、重力补偿）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Pid:
    kp: float
    ki: float = 0.0
    kd: float = 0.0
    kff: float = 0.0
    u_min: float = -math.inf
    u_max: float = math.inf
    d_filter_s: float = 0.02
    kaw: float = 1.0  # 反算抗饱和增益（相对 ki）
    integral: float = 0.0
    _d: float = 0.0
    _prev_y: float | None = None
    last: dict[str, float] = field(default_factory=dict)

    def reset(self) -> None:
        self.integral, self._d, self._prev_y = 0.0, 0.0, None

    def step(self, setpoint: float, measured: float, dt: float, feedforward: float = 0.0) -> float:
        if dt <= 0:
            raise ValueError("dt 必须为正")
        e = setpoint - measured
        if self._prev_y is None:
            self._prev_y = measured
        dy = (measured - self._prev_y) / dt
        a = dt / (self.d_filter_s + dt)
        self._d += a * (dy - self._d)
        self._prev_y = measured
        p, d = self.kp * e, -self.kd * self._d
        u_unsat = p + self.ki * self.integral + d + self.kff * feedforward
        u = min(self.u_max, max(self.u_min, u_unsat))
        # 条件积分 + 反算：饱和时积分向"刚好不饱和"回退
        if self.ki:
            self.integral += e * dt + (self.kaw / self.ki) * (u - u_unsat) * dt
        self.last = {
            "p": p,
            "i": self.ki * self.integral,
            "d": d,
            "ff": self.kff * feedforward,
            "u": u,
        }
        return u


@dataclass
class LowPass:
    tau_s: float
    y: float | None = None

    def step(self, x: float, dt: float) -> float:
        if self.y is None:
            self.y = x
        else:
            self.y += dt / (self.tau_s + dt) * (x - self.y)
        return self.y


@dataclass
class RateLimiter:
    max_rate: float
    y: float | None = None

    def step(self, x: float, dt: float) -> float:
        if self.y is None:
            self.y = x
        else:
            d = max(-self.max_rate * dt, min(self.max_rate * dt, x - self.y))
            self.y += d
        return self.y


def deadband(x: float, width: float) -> float:
    if abs(x) <= width:
        return 0.0
    return x - math.copysign(width, x)
