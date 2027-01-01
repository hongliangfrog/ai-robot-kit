"""合成传感器数据（SLAM 方案 S11）：已知真值的可复现场景，给所有 SLAM / 融合算法做测试与离线评测。

- `World`：若干线段墙（房间 + 走廊 + 柱子）；
- `raycast(pose, n_beams)`：2D 激光（射线与线段求交），可加高斯噪声、丢点；
- `trajectory_loop(...)`：绕房间一圈并回到起点的真值轨迹（有回环）；
- `odometry(truth, noise)`：带漂移的轮式里程计增量；
- `imu(truth, dt)`：陀螺仪（含零偏、噪声）与加速度计（机体系，含重力）；
- `landmarks_3d`、`project`：视觉里程计测试用的 3D 点与针孔投影。

纯 numpy，种子固定即可复现。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.types import Pose2D


@dataclass
class World:
    segments: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # (N, 4) x0 y0 x1 y1

    @staticmethod
    def rooms() -> World:
        """8 m × 6 m 的房间 + 中间隔墙（留门）+ 两根柱子：有特征、有回环、有一段走廊。"""
        s = [
            (0, 0, 8, 0),
            (8, 0, 8, 6),
            (8, 6, 0, 6),
            (0, 6, 0, 0),  # 外墙
            (4, 0, 4, 2.2),
            (4, 3.4, 4, 6),  # 隔墙（门 2.2 ~ 3.4）
            (1.8, 1.8, 2.2, 1.8),
            (2.2, 1.8, 2.2, 2.2),
            (2.2, 2.2, 1.8, 2.2),
            (1.8, 2.2, 1.8, 1.8),  # 柱子 1
            (5.8, 3.8, 6.2, 3.8),
            (6.2, 3.8, 6.2, 4.2),
            (6.2, 4.2, 5.8, 4.2),
            (5.8, 4.2, 5.8, 3.8),  # 柱子 2
        ]
        return World(np.asarray(s, dtype=np.float64))

    @staticmethod
    def corridor(length: float = 20.0, width: float = 2.0) -> World:
        """长走廊（激光退化场景）。"""
        return World(np.asarray([(0, 0, length, 0), (0, width, length, width)], dtype=np.float64))

    def raycast(self, pose: Pose2D, angles: np.ndarray, max_range: float = 8.0) -> np.ndarray:
        ox, oy = pose.x_m, pose.y_m
        th = np.asarray(angles, float) + pose.yaw_rad
        dx, dy = np.cos(th), np.sin(th)
        best = np.full(th.shape, np.inf)
        for x0, y0, x1, y1 in self.segments:
            ex, ey = x1 - x0, y1 - y0
            den = dx * ey - dy * ex
            ok = np.abs(den) > 1e-12
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((x0 - ox) * ey - (y0 - oy) * ex) / den
                u = ((x0 - ox) * dy - (y0 - oy) * dx) / den
            hit = ok & (t > 1e-6) & (u >= 0) & (u <= 1)
            best = np.where(hit & (t < best), t, best)
        best[best > max_range] = np.inf
        return best


def scan(
    world: World,
    pose: Pose2D,
    n_beams: int = 360,
    noise_m: float = 0.01,
    drop: float = 0.0,
    rng: np.random.Generator | None = None,
    max_range: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = rng or np.random.default_rng(0)
    angles = np.linspace(-math.pi, math.pi, n_beams, endpoint=False)
    r = world.raycast(pose, angles, max_range)
    fin = np.isfinite(r)
    r[fin] = r[fin] + rng.normal(0, noise_m, int(fin.sum()))
    if drop > 0:
        r[rng.random(n_beams) < drop] = np.inf
    return angles, r


def trajectory_loop(n: int = 300) -> list[Pose2D]:
    """房间里的一圈：左室 → 门 → 右室 → 门 → 回到起点（首尾重合，用于回环）。"""
    wps = [
        (1.0, 1.0),
        (3.0, 1.0),
        (3.2, 2.8),
        (5.0, 2.8),
        (7.0, 1.2),
        (7.0, 5.0),
        (5.0, 5.0),
        (4.8, 2.8),
        (3.0, 3.0),
        (1.0, 4.8),
        (1.0, 1.0),
    ]
    seg = np.array([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(wps, wps[1:])])
    s = np.linspace(0, seg.sum(), n)
    out = []
    cum = np.concatenate([[0], np.cumsum(seg)])
    for si in s:
        k = min(int(np.searchsorted(cum, si, side="right")) - 1, len(seg) - 1)
        f = (si - cum[k]) / max(seg[k], 1e-9)
        a, b = wps[k], wps[k + 1]
        out.append(
            Pose2D(
                a[0] + f * (b[0] - a[0]),
                a[1] + f * (b[1] - a[1]),
                math.atan2(b[1] - a[1], b[0] - a[0]),
            )
        )
    return out


def relative(a: Pose2D, b: Pose2D) -> Pose2D:
    """a⁻¹ ⊕ b：b 在 a 坐标系中的位姿。"""
    return a.inverse().compose(b)


def odometry(
    truth: Sequence[Pose2D],
    trans_noise: float = 0.02,
    rot_noise: float = 0.01,
    rng: np.random.Generator | None = None,
) -> list[Pose2D]:
    """带漂移的里程计（累积位姿）：每步相对运动加比例噪声。"""
    rng = rng or np.random.default_rng(1)
    out = [truth[0]]
    for a, b in zip(truth, truth[1:]):
        d = relative(a, b)
        dist = math.hypot(d.x_m, d.y_m)
        noisy = Pose2D(
            d.x_m + rng.normal(0, trans_noise * dist + 1e-5),
            d.y_m + rng.normal(0, trans_noise * dist + 1e-5),
            d.yaw_rad + rng.normal(0, rot_noise * (abs(d.yaw_rad) + dist) + 1e-5),
        )
        out.append(out[-1].compose(noisy))
    return out


def imu(
    truth: Sequence[Pose2D],
    dt: float,
    gyro_bias: float = 0.01,
    gyro_noise: float = 0.002,
    acc_noise: float = 0.02,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """平面运动的 IMU：返回 (gyro_z[N-1], acc_xyz[N-1, 3])（机体系，含重力 +9.81 于 z）。"""
    rng = rng or np.random.default_rng(2)
    n = len(truth)
    gz = np.zeros(n - 1)
    acc = np.zeros((n - 1, 3))
    vel = np.zeros((n, 2))
    for i in range(1, n):
        vel[i] = [(truth[i].x_m - truth[i - 1].x_m) / dt, (truth[i].y_m - truth[i - 1].y_m) / dt]
    for i in range(n - 1):
        dyaw = math.atan2(
            math.sin(truth[i + 1].yaw_rad - truth[i].yaw_rad),
            math.cos(truth[i + 1].yaw_rad - truth[i].yaw_rad),
        )
        gz[i] = dyaw / dt + gyro_bias + rng.normal(0, gyro_noise)
        a_w = (vel[i + 1] - vel[i]) / dt
        c, s = math.cos(truth[i].yaw_rad), math.sin(truth[i].yaw_rad)
        acc[i] = [c * a_w[0] + s * a_w[1], -s * a_w[0] + c * a_w[1], 9.81]
        acc[i] += rng.normal(0, acc_noise, 3)
    return gz, acc


def landmarks_3d(n: int = 200, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(3)
    return np.column_stack([rng.uniform(-2, 2, n), rng.uniform(-1.5, 1.5, n), rng.uniform(2, 6, n)])


def project(points_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    p = np.asarray(points_cam, float)
    return np.column_stack([fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy])
