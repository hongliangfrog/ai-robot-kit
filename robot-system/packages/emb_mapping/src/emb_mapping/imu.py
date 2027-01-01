"""IMU 处理（SLAM 方案 S2）：静止零偏标定、重力对齐、ZUPT 静止检测、平面预积分。

- `detect_static(gyro, acc, ...)`：滑动窗口内陀螺模长与加速度方差都很小 → 静止（ZUPT：零速更新的前提）；
- `calibrate_static(gyro, acc)`：静止数据 → 陀螺零偏（均值）、重力方向与模长、加计比例误差；
- `gravity_align(acc_mean)`：把 IMU 系重力方向旋到 −z 的旋转（初始化横滚 / 俯仰）；
- `Preintegrator`：两关键帧之间的 IMU 预积分（平面：Δyaw、Δv、Δp，Forster 2017 的 2D 简化），
  带零偏一阶修正雅可比（零偏更新时无需重新积分）与协方差传播，供位姿图 / EKF 作相对约束；
- `GyroBiasEstimator`：运行中遇到静止段自动更新零偏（指数平均）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

G = 9.80665


def detect_static(
    gyro: np.ndarray,
    acc: np.ndarray,
    window: int = 50,
    gyro_thresh: float = 0.02,
    acc_std_thresh: float = 0.05,
) -> np.ndarray:
    """每个样本是否处于静止段（窗口居中）。gyro: (N,) 或 (N, 3)；acc: (N, 3)。"""
    g = np.asarray(gyro, float)
    gnorm = np.abs(g) if g.ndim == 1 else np.linalg.norm(g, axis=1)
    a = np.asarray(acc, float)
    n = len(gnorm)
    out = np.zeros(n, dtype=bool)
    h = window // 2
    for i in range(n):
        lo, hi = max(0, i - h), min(n, i + h + 1)
        # 陀螺：窗口内角速度去掉零偏（中位数）后的最大偏离小于阈值；加计：模长的标准差小于阈值
        g_win = gnorm[lo:hi]
        out[i] = (
            float(np.max(np.abs(g_win - np.median(g_win)))) < gyro_thresh
            and float(np.linalg.norm(a[lo:hi], axis=1).std()) < acc_std_thresh
        )
    return out


@dataclass(frozen=True)
class StaticCalibration:
    gyro_bias: np.ndarray
    gravity_dir: np.ndarray
    acc_scale: float
    samples: int


def calibrate_static(gyro: np.ndarray, acc: np.ndarray) -> StaticCalibration:
    g = np.asarray(gyro, float)
    a = np.asarray(acc, float)
    if len(a) < 20:
        raise ValueError("静止标定至少需要 20 个样本（建议 2 秒以上）")
    mean_a = a.mean(axis=0)
    norm = float(np.linalg.norm(mean_a))
    return StaticCalibration(
        g.mean(axis=0) if g.ndim > 1 else np.array([float(g.mean())]),
        mean_a / norm,
        G / norm,
        len(a),
    )


def gravity_align(acc_mean: np.ndarray) -> np.ndarray:
    """返回 R（3×3），使 R @ acc_mean 指向 +z（静止时加计测到的是"向上"的比力）。"""
    a = np.asarray(acc_mean, float)
    a = a / np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, z)
    s = float(np.linalg.norm(v))
    c = float(a @ z)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


@dataclass
class Preintegrator:
    """平面 IMU 预积分：状态 (Δyaw, Δvx, Δvy, Δpx, Δpy)，表达在起始帧机体系。"""

    gyro_bias: float = 0.0
    acc_bias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    gyro_noise: float = 0.002  # rad/s/√Hz
    acc_noise: float = 0.02  # m/s²/√Hz
    dyaw: float = 0.0
    dv: np.ndarray = field(default_factory=lambda: np.zeros(2))
    dp: np.ndarray = field(default_factory=lambda: np.zeros(2))
    dt_sum: float = 0.0
    cov: np.ndarray = field(default_factory=lambda: np.zeros((5, 5)))
    # 对陀螺零偏的一阶雅可比（Δyaw, Δv, Δp 对 bg 的导数）
    J_bg: np.ndarray = field(default_factory=lambda: np.zeros(5))

    def reset(self) -> None:
        self.dyaw, self.dt_sum = 0.0, 0.0
        self.dv, self.dp = np.zeros(2), np.zeros(2)
        self.cov = np.zeros((5, 5))
        self.J_bg = np.zeros(5)

    def integrate(self, gyro_z: float, acc_xy: np.ndarray, dt: float) -> None:
        w = float(gyro_z) - self.gyro_bias
        a = np.asarray(acc_xy, float)[:2] - self.acc_bias
        c, s = math.cos(self.dyaw), math.sin(self.dyaw)
        R = np.array([[c, -s], [s, c]])
        Ra = R @ a
        dR_dyaw = np.array([[-s, -c], [c, -s]]) @ a
        # 状态转移（对误差状态）
        F = np.eye(5)
        F[1:3, 0] = dR_dyaw * dt
        F[3:5, 0] = 0.5 * dR_dyaw * dt * dt
        F[3:5, 1:3] = np.eye(2) * dt
        Gm = np.zeros((5, 3))
        Gm[0, 0] = dt
        Gm[1:3, 1:3] = R * dt
        Gm[3:5, 1:3] = 0.5 * R * dt * dt
        Q = np.diag([self.gyro_noise**2, self.acc_noise**2, self.acc_noise**2]) / max(dt, 1e-6)
        self.cov = F @ self.cov @ F.T + Gm @ Q @ Gm.T
        # 零偏雅可比：d(state)/d(bg) 递推
        self.J_bg = F @ self.J_bg + np.array([-dt, 0, 0, 0, 0])
        self.dp = self.dp + self.dv * dt + 0.5 * Ra * dt * dt
        self.dv = self.dv + Ra * dt
        self.dyaw = self.dyaw + w * dt
        self.dt_sum += dt

    def corrected(self, new_gyro_bias: float) -> tuple[float, np.ndarray, np.ndarray]:
        """零偏更新后的预积分量（一阶修正，不重新积分）。"""
        db = float(new_gyro_bias) - self.gyro_bias
        d = self.J_bg * db
        return self.dyaw + d[0], self.dv + d[1:3], self.dp + d[3:5]


@dataclass
class GyroBiasEstimator:
    alpha: float = 0.05
    bias: float = 0.0
    updates: int = 0

    def update(self, gyro_window: np.ndarray, static: bool) -> float:
        if static and len(gyro_window):
            m = float(np.mean(gyro_window))
            self.bias = m if self.updates == 0 else (1 - self.alpha) * self.bias + self.alpha * m
            self.updates += 1
        return self.bias
