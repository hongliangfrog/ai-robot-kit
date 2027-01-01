"""时间同步（SLAM 方案 S1）：传感器时钟偏差估计、固定延迟估计、按时间戳插值。

多传感器融合最常见的隐性误差是时间：相机帧晚 30 ms、IMU 时钟每小时漂 50 ms，旋转时就是几度的误差。

- `ClockSync`：设备时间戳 ↔ 主机接收时间的线性关系 `host = a·device + b`，
  用"下包络"鲁棒回归（传输延迟只会让接收时间更晚，取每个窗口的最早到达点拟合，参考 Olson 2010 被动同步）；
- `estimate_delay(sig_a, sig_b, dt, max_lag)`：两路信号（例如相机视觉角速度与陀螺仪角速度）的互相关，
  返回 b 相对 a 的延迟（秒），用于标定固定延迟；
- `Interpolator`：按时间戳缓存、线性插值（位姿插值 yaw 走最短弧），查询过期 / 越界返回 None。
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ClockSync:
    window: int = 400
    bucket_s: float = 1.0
    samples: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=400))
    a: float = 1.0
    b: float = 0.0

    def add(self, device_s: float, host_s: float) -> None:
        self.samples.append((float(device_s), float(host_s)))
        if len(self.samples) >= 4:
            self._fit()

    def _fit(self) -> None:
        d = np.array(self.samples)
        # 每 bucket_s 秒取一个"最早到达"点（延迟最小 → 最接近真实关系）
        key = np.floor((d[:, 0] - d[0, 0]) / self.bucket_s)
        pts = []
        for k in np.unique(key):
            sel = d[key == k]
            off = sel[:, 1] - sel[:, 0]
            pts.append(sel[int(np.argmin(off))])
        p = np.array(pts)
        if len(p) >= 2:
            A = np.column_stack([p[:, 0], np.ones(len(p))])
            (self.a, self.b), *_ = np.linalg.lstsq(A, p[:, 1], rcond=None)
        else:
            self.a, self.b = 1.0, float(p[0, 1] - p[0, 0])

    def to_host(self, device_s: float) -> float:
        return float(self.a * device_s + self.b)

    @property
    def drift_ppm(self) -> float:
        return float((self.a - 1.0) * 1e6)


def estimate_delay(
    sig_a: Sequence[float], sig_b: Sequence[float], dt: float, max_lag_s: float = 0.2
) -> float:
    """互相关估计 b 相对 a 的延迟（b(t) ≈ a(t − delay)），亚采样精度（抛物线插值）。"""
    a = np.asarray(sig_a, float)
    b = np.asarray(sig_b, float)
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    max_lag = int(max_lag_s / dt)
    lags = np.arange(-max_lag, max_lag + 1)
    cc = np.array(
        [np.dot(a[max(0, -k) : n - max(0, k)], b[max(0, k) : n - max(0, -k)]) for k in lags]
    )
    # 按重叠长度归一化（未归一化时，|lag| 越大重叠越短、相关值越小，峰被系统性拉向 0 → 延迟被低估）
    overlap = (n - np.abs(lags)).astype(float)
    cc = cc / np.maximum(overlap, 1.0)
    i = int(np.argmax(cc))
    if not 0 < i < len(cc) - 1:
        return float(lags[i] * dt)
    # 亚采样：在整数峰 ±1 个采样之间，把 b 按候选延迟平移（线性插值）后**最小化与 a 的残差**（黄金分割搜索）。
    # 抛物线插值对宽带信号偏差可达 0.3 个采样；而重叠区上的平均乘积在峰附近几乎是平的（受重叠长度影响），
    # 残差在真实延迟处有尖锐的极小值
    t = np.arange(n) * dt

    def corr(delay: float) -> float:  # 返回负残差（越大越好）
        shifted = np.interp(t + delay, t, b, left=np.nan, right=np.nan)
        m = np.isfinite(shifted)
        return -float(np.mean((a[m] - shifted[m]) ** 2)) if m.any() else -math.inf

    lo_s, hi_s = (lags[i] - 1) * dt, (lags[i] + 1) * dt
    g = (math.sqrt(5) - 1) / 2
    c1, c2 = hi_s - g * (hi_s - lo_s), lo_s + g * (hi_s - lo_s)
    f1, f2 = corr(c1), corr(c2)
    for _ in range(40):
        if f1 > f2:
            hi_s, c2, f2 = c2, c1, f1
            c1 = hi_s - g * (hi_s - lo_s)
            f1 = corr(c1)
        else:
            lo_s, c1, f1 = c1, c2, f2
            c2 = lo_s + g * (hi_s - lo_s)
            f2 = corr(c2)
    return float((lo_s + hi_s) / 2)


class Interpolator:
    """按时间戳的值缓存 + 线性插值。值为向量；`angle_idx` 指定哪些分量是角度（最短弧插值）。"""

    def __init__(self, max_age_s: float = 2.0, angle_idx: Sequence[int] = ()) -> None:
        self.max_age_s = float(max_age_s)
        self.angle_idx = tuple(angle_idx)
        self.t: list[float] = []
        self.v: list[np.ndarray] = []

    def add(self, t: float, value: Sequence[float]) -> None:
        if self.t and t <= self.t[-1]:
            return  # 乱序 / 重复丢弃
        self.t.append(float(t))
        self.v.append(np.asarray(value, float))
        while self.t and self.t[-1] - self.t[0] > self.max_age_s:
            self.t.pop(0)
            self.v.pop(0)

    def at(self, t: float) -> np.ndarray | None:
        if len(self.t) < 2 or t < self.t[0] or t > self.t[-1]:
            return None
        i = bisect.bisect_right(self.t, t)
        i = min(max(i, 1), len(self.t) - 1)
        t0, t1 = self.t[i - 1], self.t[i]
        f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        v0, v1 = self.v[i - 1], self.v[i]
        out = v0 + f * (v1 - v0)
        for k in self.angle_idx:
            d = math.atan2(math.sin(v1[k] - v0[k]), math.cos(v1[k] - v0[k]))
            out[k] = math.atan2(math.sin(v0[k] + f * d), math.cos(v0[k] + f * d))
        return out
