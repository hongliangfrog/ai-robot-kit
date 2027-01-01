"""六维力 / 力矩传感器（平台缺口 G6）。

    ft = SimFtSensor(contact=lambda: world_force())      # 仿真：由场景给出接触力
    ft.connect(); ft.tare()                               # 去零偏（空载、静止时）
    w = ft.read()                                         # Wrench(force_n, torque_nm, stamp_s)（已补偿）

- `GravityCompensator`：工具 / 负载质量 m、质心 c（传感器系）→ 重力在传感器系的力 / 力矩（随姿态变化），
  读数减去它才是外力；`identify(samples)` 用多姿态静止数据最小二乘辨识 m、c 与零偏；
- `FtSensorBase.read_raw()` 由具体驱动实现（ATI / Robotiq / 坤维等，走以太网 / CAN / 串口）；
  `read()` = 原始 − 零偏 − 重力项，并做一阶低通（`filter_tau_s`）；
- 过载保护：|F| > `overload_n` → `overloaded = True`（调用方停止运动）。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.errors import DeviceNotConnectedError


@dataclass(frozen=True)
class Wrench:
    force_n: np.ndarray
    torque_nm: np.ndarray
    stamp_s: float

    @property
    def vector(self) -> np.ndarray:
        return np.concatenate([self.force_n, self.torque_nm])


@dataclass
class GravityCompensator:
    mass_kg: float = 0.0
    com_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    g: float = 9.80665

    def wrench(self, R_world_sensor: np.ndarray) -> np.ndarray:
        """负载重力在传感器系下的 [F, τ]。"""
        gw = np.array([0.0, 0.0, -self.g * self.mass_kg])
        f = np.asarray(R_world_sensor, float).T @ gw
        return np.concatenate([f, np.cross(self.com_m, f)])

    @staticmethod
    def identify(
        rotations: Sequence[np.ndarray], readings: Sequence[np.ndarray], g: float = 9.80665
    ) -> tuple[GravityCompensator, np.ndarray]:
        """≥ 3 个不同姿态的静止读数 → (补偿器, 零偏 6 维)。

        力：F_meas = Rᵀ·(0,0,−m g) + b_f     → 对 [m, b_f] 线性；
        力矩：τ_meas = c × F_grav + b_τ = −[F_grav]× c + b_τ → 对 [c, b_τ] 线性。
        """
        Rs = [np.asarray(R, float) for R in rotations]
        W = [np.asarray(w, float) for w in readings]
        if len(Rs) < 3:
            raise ValueError("至少需要 3 个姿态")
        A = np.vstack([np.hstack([(R.T @ np.array([0, 0, -g]))[:, None], np.eye(3)]) for R in Rs])
        y = np.concatenate([w[:3] for w in W])
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        m, bf = float(sol[0]), sol[1:]

        def skew(v: np.ndarray) -> np.ndarray:
            return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

        B = np.vstack([np.hstack([-skew(R.T @ np.array([0, 0, -g * m])), np.eye(3)]) for R in Rs])
        z = np.concatenate([w[3:] for w in W])
        sol2, *_ = np.linalg.lstsq(B, z, rcond=None)
        return GravityCompensator(m, sol2[:3], g), np.concatenate([bf, sol2[3:]])


class FtSensorBase:
    """驱动基类：子类实现 `_connect()` / `read_raw()`。"""

    def __init__(
        self,
        name: str = "wrist_ft",
        filter_tau_s: float = 0.01,
        overload_n: float = 150.0,
        orientation: Callable[[], np.ndarray] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.filter_tau_s = float(filter_tau_s)
        self.overload_n = float(overload_n)
        self.orientation = orientation  # () -> R_world_sensor（重力补偿用）
        self.clock = clock
        self.bias = np.zeros(6)
        self.gravity = GravityCompensator()
        self.overloaded = False
        self._connected = False
        self._y: np.ndarray | None = None
        self._t: float | None = None

    def _connect(self) -> None:
        pass

    def read_raw(self) -> np.ndarray:  # pragma: no cover - 接口
        raise NotImplementedError

    def connect(self) -> None:
        if not self._connected:
            self._connect()
            self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def reset_overload(self) -> bool:
        """清除过载锁存（迭代 v10）。调用方应先确认已卸载：当前读数仍超限时不清除并返回 False。"""
        if not self._connected:
            raise DeviceNotConnectedError(f"{self.name} 未连接")
        self.overloaded = False
        self._y = None  # 不让滤波器里残留的大力值立刻重新触发
        self.read()  # read() 超限会重新置位
        return not self.overloaded

    def tare(self, samples: int = 20) -> np.ndarray:
        """空载静止时调用：记录零偏（已减去当前姿态下的负载重力）。"""
        if not self._connected:
            raise DeviceNotConnectedError(f"{self.name} 未连接")
        acc = np.mean([self.read_raw() for _ in range(max(1, samples))], axis=0)
        R = self.orientation() if self.orientation is not None else np.eye(3)
        self.bias = acc - self.gravity.wrench(R)
        self._y = None
        return self.bias.copy()

    def read(self) -> Wrench:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self.name} 未连接")
        raw = np.asarray(self.read_raw(), float)
        R = self.orientation() if self.orientation is not None else np.eye(3)
        w = raw - self.bias - self.gravity.wrench(R)
        now = self.clock()
        if self._y is None or self._t is None or self.filter_tau_s <= 0:
            self._y = w
        else:
            dt = max(0.0, now - self._t)
            self._y = self._y + dt / (self.filter_tau_s + dt) * (w - self._y)
        self._t = now
        f = self._y[:3]
        if float(np.linalg.norm(f)) > self.overload_n:
            self.overloaded = True
        return Wrench(f.copy(), self._y[3:].copy(), now)


class SimFtSensor(FtSensorBase):
    """仿真传感器：`contact()` 返回外力 6 维（传感器系）；可加噪声与固定零偏（测试去零偏）。"""

    def __init__(
        self,
        contact: Callable[[], Sequence[float]] | None = None,
        noise: float = 0.0,
        raw_bias: Sequence[float] | None = None,
        seed: int = 0,
        **kw: object,
    ) -> None:
        super().__init__(**kw)  # type: ignore[arg-type]
        self.contact: Callable[[], Sequence[float] | np.ndarray] = contact or (lambda: np.zeros(6))
        self.noise = float(noise)
        self.raw_bias = np.zeros(6) if raw_bias is None else np.asarray(raw_bias, float)
        self.rng = np.random.default_rng(seed)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: Any) -> SimFtSensor:
        """注册表入口（`robot.ft_sensors: {left_wrist: {type: sim, noise: 0.05}}`）。无接触源 → 读数为零（加噪声）。"""
        c = {k: v for k, v in dict(cfg).items() if k != "type"}
        clock = getattr(getattr(ctx, "clock", None), "now_s", None)
        if clock is not None:
            c.setdefault("clock", clock)
        return cls(**c)

    def read_raw(self) -> np.ndarray:
        R = self.orientation() if self.orientation is not None else np.eye(3)
        w = np.asarray(self.contact(), float) + self.raw_bias + self.gravity.wrench(R)
        out: np.ndarray = w + (self.rng.normal(0, self.noise, 6) if self.noise > 0 else 0.0)
        return out
