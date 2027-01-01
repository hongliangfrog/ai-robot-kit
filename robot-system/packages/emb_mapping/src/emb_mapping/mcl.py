"""粒子滤波全局定位（SLAM 方案 S8，AMCL 的核心）：开机不知道在哪 / 被人搬动（绑架）后自己找回位置。

- 运动模型：里程计增量 (rot1, trans, rot2) 分解 + α 噪声（Thrun《概率机器人》5.4）；
- 观测模型：似然场（复用 `scan_localizer.LikelihoodField`），每帧下采样 `beams` 条激光；
- 重采样：有效粒子数 N_eff < `resample_ratio`·N 时低方差重采样；
- 绑架恢复：短期 / 长期平均似然比下降时按比例注入随机粒子（AMCL 的 α_slow / α_fast）；
- 输出：加权均值位姿（角度用圆均值）、协方差、是否收敛（位置标准差 < `converged_std_m`）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from emb_core.types import Pose2D
from emb_mapping.occupancy import OccupancyGrid
from emb_mapping.scan_localizer import LikelihoodField


@dataclass(frozen=True)
class McConfig:
    particles: int = 2000
    alphas: tuple[float, float, float, float] = (0.05, 0.02, 0.05, 0.02)
    sigma_hit_m: float = 0.1
    z_rand: float = 0.05  # 随机测量的权重（容忍动态障碍）
    beams: int = 60
    max_range_m: float = 8.0
    resample_ratio: float = 0.5
    alpha_slow: float = 0.001
    alpha_fast: float = 0.1
    converged_std_m: float = 0.15


@dataclass
class ParticleFilter:
    grid: OccupancyGrid
    config: McConfig = field(default_factory=McConfig)
    seed: int = 0
    p: np.ndarray = field(init=False)
    w: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.field = LikelihoodField(self.grid, self.config.sigma_hit_m)
        free = np.argwhere(self.grid.inflate(0.1).grid == 0)
        self._free_xy = (
            np.array([self.grid.cell_to_world(int(ix), int(iy)) for iy, ix in free])
            if len(free)
            else np.zeros((1, 2))
        )
        self._w_slow = self._w_fast = 0.0
        self.global_init()

    def _random(self, n: int) -> np.ndarray:
        k = self.rng.integers(0, len(self._free_xy), n)
        xy = self._free_xy[k] + self.rng.uniform(-0.5, 0.5, (n, 2)) * self.grid.resolution_m
        return np.column_stack([xy, self.rng.uniform(-math.pi, math.pi, n)])

    def global_init(self) -> None:
        self.p = self._random(self.config.particles)
        self.w = np.full(len(self.p), 1.0 / len(self.p))

    def init_at(self, pose: Pose2D, std_xy: float = 0.2, std_yaw: float = 0.2) -> None:
        n = self.config.particles
        self.p = np.column_stack(
            [
                self.rng.normal(pose.x_m, std_xy, n),
                self.rng.normal(pose.y_m, std_xy, n),
                self.rng.normal(pose.yaw_rad, std_yaw, n),
            ]
        )
        self.w = np.full(n, 1.0 / n)

    def motion(self, prev_odom: Pose2D, odom: Pose2D) -> None:
        dx, dy = odom.x_m - prev_odom.x_m, odom.y_m - prev_odom.y_m
        trans = math.hypot(dx, dy)
        rot1 = math.atan2(dy, dx) - prev_odom.yaw_rad if trans > 1e-3 else 0.0
        rot2 = odom.yaw_rad - prev_odom.yaw_rad - rot1
        a1, a2, a3, a4 = self.config.alphas
        n = len(self.p)
        r1 = rot1 - self.rng.normal(0, math.sqrt(a1 * rot1**2 + a2 * trans**2) + 1e-6, n)
        tr = trans - self.rng.normal(
            0, math.sqrt(a3 * trans**2 + a4 * (rot1**2 + rot2**2)) + 1e-6, n
        )
        r2 = rot2 - self.rng.normal(0, math.sqrt(a1 * rot2**2 + a2 * trans**2) + 1e-6, n)
        self.p[:, 0] += tr * np.cos(self.p[:, 2] + r1)
        self.p[:, 1] += tr * np.sin(self.p[:, 2] + r1)
        self.p[:, 2] = np.arctan2(np.sin(self.p[:, 2] + r1 + r2), np.cos(self.p[:, 2] + r1 + r2))

    def observe(self, angles: np.ndarray, ranges: np.ndarray) -> None:
        c = self.config
        a = np.asarray(angles, float)
        r = np.asarray(ranges, float)
        ok = np.isfinite(r) & (r < c.max_range_m) & (r > 0.05)
        idx = np.nonzero(ok)[0]
        if len(idx) == 0:
            return
        idx = idx[np.linspace(0, len(idx) - 1, min(c.beams, len(idx))).astype(int)]
        a, r = a[idx], r[idx]
        th = self.p[:, 2:3] + a[None, :]
        xs = self.p[:, 0:1] + r[None, :] * np.cos(th)
        ys = self.p[:, 1:2] + r[None, :] * np.sin(th)
        like = self.field.score(xs.ravel(), ys.ravel()).reshape(xs.shape)
        like = (1 - c.z_rand) * like + c.z_rand
        logw = np.log(like).sum(axis=1)
        logw -= logw.max()
        lw = np.exp(logw)
        w_avg = float(np.mean(np.exp(np.log(like).mean(axis=1))))  # 每条光束的几何平均似然
        self._w_slow += c.alpha_slow * (w_avg - self._w_slow) if self._w_slow else w_avg
        self._w_fast += c.alpha_fast * (w_avg - self._w_fast) if self._w_fast else w_avg
        self.w = self.w * lw
        s = self.w.sum()
        self.w = self.w / s if s > 0 else np.full(len(self.w), 1.0 / len(self.w))
        if 1.0 / float(np.sum(self.w**2)) < c.resample_ratio * len(self.w):
            self.resample()

    def resample(self) -> None:
        n = len(self.p)
        inject = max(0.0, 1.0 - self._w_fast / self._w_slow) if self._w_slow > 0 else 0.0
        n_rand = int(n * min(inject, 0.5))
        m = n - n_rand
        pos = (self.rng.random() + np.arange(m)) / m
        cum = np.cumsum(self.w)
        cum[-1] = 1.0
        keep = self.p[np.searchsorted(cum, pos)]
        self.p = np.vstack([keep, self._random(n_rand)]) if n_rand else keep
        self.w = np.full(n, 1.0 / n)

    def estimate(self) -> tuple[Pose2D, np.ndarray, bool]:
        w = self.w
        mx, my = float(w @ self.p[:, 0]), float(w @ self.p[:, 1])
        yaw = math.atan2(float(w @ np.sin(self.p[:, 2])), float(w @ np.cos(self.p[:, 2])))
        d = self.p[:, :2] - [mx, my]
        cov = (d * w[:, None]).T @ d
        std = math.sqrt(max(cov[0, 0], cov[1, 1]))
        return Pose2D(mx, my, yaw), cov, std < self.config.converged_std_m
