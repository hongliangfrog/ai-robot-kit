"""底盘运动学（产业级清单 1.1）：差速、全向（三轮 / 四轮 omni）、麦克纳姆，统一接口。

    m = Mecanum(wheel_radius=0.05, lx=0.2, ly=0.18)
    w = m.inverse(vx, vy, wz)        # 机体速度 → 各轮角速度（rad/s）
    vx, vy, wz = m.forward(w)        # 轮速 → 机体速度（里程计）
    w = m.limit(w, max_wheel)        # 任一轮超限时**等比例**缩放全部轮速（保持运动方向，不是逐轮截断）

差速底盘 `inverse` 会忽略 vy（不可实现），`feasible(vx, vy, wz)` 报告能否实现。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


class BaseModel:
    J: np.ndarray  # 轮速 = J · [vx, vy, wz]

    def inverse(self, vx: float, vy: float, wz: float) -> np.ndarray:
        out: np.ndarray = self.J @ np.array([vx, vy, wz])
        return out

    def forward(self, wheels: Sequence[float]) -> tuple[float, float, float]:
        v = np.linalg.pinv(self.J) @ np.asarray(wheels, float)
        return float(v[0]), float(v[1]), float(v[2])

    @staticmethod
    def limit(wheels: Sequence[float], max_wheel: float) -> np.ndarray:
        w = np.asarray(wheels, float)
        m = float(np.max(np.abs(w))) if w.size else 0.0
        return w * (max_wheel / m) if m > max_wheel > 0 else w

    def feasible(self, vx: float, vy: float, wz: float, tol: float = 1e-6) -> bool:
        """机体速度能否被这个底盘实现：轮速反解后再正解，应回到原速度（差速底盘的 vy ≠ 0 不可实现）。"""
        v = np.array([vx, vy, wz])
        back = np.linalg.pinv(self.J) @ (self.J @ v)
        return bool(np.linalg.norm(back - v) < tol * max(1.0, float(np.linalg.norm(v))))


@dataclass
class DiffDrive(BaseModel):
    wheel_radius: float
    track: float  # 左右轮距

    def __post_init__(self) -> None:
        r, b = self.wheel_radius, self.track
        self.J = np.array([[1 / r, 0.0, -b / (2 * r)], [1 / r, 0.0, b / (2 * r)]])  # [左, 右]


@dataclass
class Mecanum(BaseModel):
    wheel_radius: float
    lx: float  # 轮心到中心的纵向距离
    ly: float  # 横向距离

    def __post_init__(self) -> None:
        r, k = self.wheel_radius, self.lx + self.ly
        # 顺序：左前、右前、左后、右后（X 形辊子）
        self.J = np.array([[1, -1, -k], [1, 1, k], [1, 1, -k], [1, -1, k]], float) / r


@dataclass
class Omni(BaseModel):
    wheel_radius: float
    radius: float  # 轮到中心距离
    angles_rad: tuple[float, ...] = (
        math.pi / 2,
        math.pi / 2 + 2 * math.pi / 3,
        math.pi / 2 + 4 * math.pi / 3,
    )

    def __post_init__(self) -> None:
        rows = [[-math.sin(a), math.cos(a), self.radius] for a in self.angles_rad]
        self.J = np.array(rows) / self.wheel_radius


def integrate(
    pose: tuple[float, float, float], v: tuple[float, float, float], dt: float
) -> tuple[float, float, float]:
    """机体速度积分（中点法，转弯时比欧拉更准）。"""
    x, y, th = pose
    vx, vy, wz = v
    thm = th + wz * dt / 2
    c, s = math.cos(thm), math.sin(thm)
    return (
        x + (c * vx - s * vy) * dt,
        y + (s * vx + c * vy) * dt,
        math.atan2(math.sin(th + wz * dt), math.cos(th + wz * dt)),
    )
