"""笛卡尔阻抗 / 导纳控制（产业级清单 1.1）：让手臂"软"一点——擦桌子、开门、交接物品、被人推时顺从。

SO-101 是位置环舵机，不能直接给力矩。工业上对位置控制的机器人用**导纳控制**：
    M ẍ + D ẋ + K (x − x_ref) = F_ext
测量（或估计）外力 F_ext → 积分出柔顺位移 x → 作为位置指令（经 IK、安全链）下发。

- 外力来源：腕部力传感器（有的话）/ 关节力矩残差映射到末端 `F = J⁻ᵀ τ_res`（`collision_detect` 的残差）；
- `AdmittanceController.step(F_ext, dt)` → 相对参考位姿的偏移（3 维平移，可扩展到 6 维）；
- 稳定性：离散实现用半隐式欧拉；`max_offset_m` 限幅；F 低于 `deadband_n` 视为 0（传感器噪声）；
- `force_from_torque(J, tau)`：阻尼伪逆把关节力矩残差映射成末端力。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class AdmittanceController:
    mass: np.ndarray = field(default_factory=lambda: np.full(3, 2.0))  # kg
    damping: np.ndarray = field(default_factory=lambda: np.full(3, 40.0))  # N·s/m
    stiffness: np.ndarray = field(
        default_factory=lambda: np.full(3, 200.0)
    )  # N/m（0 = 纯阻尼，推到哪停到哪）
    max_offset_m: float = 0.05
    max_speed_m_s: float = 0.1
    deadband_n: float = 1.0
    x: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @staticmethod
    def critically_damped(mass: float, stiffness: float) -> float:
        return 2.0 * float(np.sqrt(mass * stiffness))

    def reset(self) -> None:
        self.x = np.zeros(3)
        self.v = np.zeros(3)

    def step(self, f_ext: Sequence[float], dt: float) -> np.ndarray:
        f = np.asarray(f_ext, float)[:3].copy()
        mag = float(np.linalg.norm(f))
        f = np.zeros(3) if mag < self.deadband_n else f * (mag - self.deadband_n) / mag
        acc = (f - self.damping * self.v - self.stiffness * self.x) / self.mass
        self.v = self.v + acc * dt
        sp = float(np.linalg.norm(self.v))
        if sp > self.max_speed_m_s:
            self.v *= self.max_speed_m_s / sp
        self.x = self.x + self.v * dt
        n = float(np.linalg.norm(self.x))
        if n > self.max_offset_m:
            u = self.x / n
            self.x = u * self.max_offset_m
            out = float(self.v @ u)
            if out > 0:
                self.v = self.v - out * u  # 顶到限幅：去掉继续向外的速度分量
        return self.x.copy()


def force_from_torque(J: np.ndarray, tau: Sequence[float], damping: float = 0.01) -> np.ndarray:
    """F = (J Jᵀ + λ²I)⁻¹ J τ（阻尼伪逆的转置形式，奇异附近不爆）。J 为 3×n 或 6×n。"""
    J = np.asarray(J, float)
    t = np.asarray(tau, float)
    return np.linalg.solve(J @ J.T + damping**2 * np.eye(J.shape[0]), J @ t)
