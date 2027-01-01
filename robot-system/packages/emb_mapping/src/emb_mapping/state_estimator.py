"""平面底盘状态估计（差距 §2 状态估计）：误差状态 EKF 融合轮速里程计、IMU 角速度与激光扫描匹配。

以前：里程计预测 + 激光匹配直接覆盖（得分过阈值就采纳），没有不确定性，也不知道"定位靠不靠得住"。
产业界做法（robot_localization / Cartographer 前端的最小版）：

- 状态 x = [x, y, yaw]，协方差 P（3×3）；
- **预测**：轮速里程计增量（机体系 dx, dy, dyaw）；IMU 陀螺仪角速度可替代轮速的 dyaw（打滑时轮速的转角不可信）；
  过程噪声与行驶距离 / 转角成正比；
- **更新**：激光匹配给出的绝对位姿观测 z，观测噪声随匹配得分变化（得分低 → 噪声大）；
  **马氏距离门限**拒绝离群观测（匹配到了错误的走廊 / 被人挡住）；
- **健康**：协方差迹 → 定位置信度；连续拒绝观测或协方差过大 → `lost`，上层触发重定位。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from emb_core.types import FloatArray, Pose2D, wrap_angle_rad


@dataclass(frozen=True)
class EstimatorConfig:
    odom_trans_noise: float = 0.03  # 每米平移的标准差（米）
    odom_rot_noise: float = 0.05  # 每弧度转角的标准差（弧度）
    odom_base_noise: float = 0.002  # 每步最小噪声
    gyro_noise_rad_s: float = 0.01  # 陀螺仪角速度标准差
    scan_xy_noise: float = 0.02  # 得分 1.0 时激光观测的位置标准差
    scan_yaw_noise: float = 0.02
    gate_chi2: float = 11.34  # 3 自由度 χ² 99% 分位
    lost_trace: float = 0.25  # 协方差迹超过此值 → 丢失
    lost_rejections: int = 8  # 连续拒绝观测次数 → 丢失


@dataclass
class EstimatorHealth:
    confidence: float
    lost: bool
    accepted: int
    rejected: int
    consecutive_rejections: int
    last_nis: float


@dataclass
class PlanarEKF:
    config: EstimatorConfig = field(default_factory=EstimatorConfig)
    x: FloatArray = field(default_factory=lambda: np.zeros(3))
    P: FloatArray = field(default_factory=lambda: np.diag([0.05, 0.05, 0.05]) ** 2)
    accepted: int = 0
    rejected: int = 0
    consecutive_rejections: int = 0
    last_nis: float = 0.0

    def reset(self, pose: Pose2D, std_xy: float = 0.05, std_yaw: float = 0.05) -> None:
        self.x = np.array([pose.x_m, pose.y_m, pose.yaw_rad])
        self.P = np.diag([std_xy, std_xy, std_yaw]) ** 2
        self.consecutive_rejections = 0

    @property
    def pose(self) -> Pose2D:
        return Pose2D(float(self.x[0]), float(self.x[1]), float(self.x[2]))

    def predict(
        self, dx_body: float, dy_body: float, dyaw: float, gyro_dyaw: float | None = None
    ) -> None:
        """机体系增量预测。给了 `gyro_dyaw`（陀螺仪积分的转角）时用它替代轮速转角。"""
        c = self.config
        th = float(self.x[2])
        rot = gyro_dyaw if gyro_dyaw is not None else dyaw
        ct, st = math.cos(th), math.sin(th)
        self.x = np.array(
            [
                self.x[0] + ct * dx_body - st * dy_body,
                self.x[1] + st * dx_body + ct * dy_body,
                wrap_angle_rad(th + rot),
            ]
        )
        F = np.array(
            [[1, 0, -st * dx_body - ct * dy_body], [0, 1, ct * dx_body - st * dy_body], [0, 0, 1]]
        )
        dist = math.hypot(dx_body, dy_body)
        s_t = c.odom_base_noise + c.odom_trans_noise * dist
        s_r = (
            (c.odom_base_noise + c.gyro_noise_rad_s * 0.05)
            if gyro_dyaw is not None
            else (c.odom_base_noise + c.odom_rot_noise * abs(dyaw) + 0.2 * c.odom_rot_noise * dist)
        )
        Q = np.diag([s_t**2, s_t**2, s_r**2])
        self.P = F @ self.P @ F.T + Q

    def update_pose(self, z: Pose2D, score: float = 1.0) -> bool:
        """绝对位姿观测（激光匹配）。返回是否被采纳。得分 ∈ (0, 1]，越低噪声越大。"""
        c = self.config
        s = max(float(score), 0.05)
        R = np.diag(
            [(c.scan_xy_noise / s) ** 2, (c.scan_xy_noise / s) ** 2, (c.scan_yaw_noise / s) ** 2]
        )
        y = np.array([z.x_m - self.x[0], z.y_m - self.x[1], wrap_angle_rad(z.yaw_rad - self.x[2])])
        S = self.P + R
        nis = float(y @ np.linalg.solve(S, y))
        self.last_nis = nis
        if nis > c.gate_chi2:
            self.rejected += 1
            self.consecutive_rejections += 1
            return False
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = wrap_angle_rad(float(self.x[2]))
        I_K = np.eye(3) - K
        self.P = I_K @ self.P @ I_K.T + K @ R @ K.T  # Joseph 形式，数值稳定
        self.accepted += 1
        self.consecutive_rejections = 0
        return True

    def health(self) -> EstimatorHealth:
        c = self.config
        tr = float(np.trace(self.P))
        conf = float(math.exp(-tr / max(c.lost_trace / 3, 1e-9)))
        lost = tr > c.lost_trace or self.consecutive_rejections >= c.lost_rejections
        return EstimatorHealth(
            conf, lost, self.accepted, self.rejected, self.consecutive_rejections, self.last_nis
        )
