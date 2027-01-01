"""多人跟踪（能力盘点 §不具备 5：人多的场景只测过单个行人）。

以前导航只看"激光最近点"：一个人会让行，一群人会来回让、互相等（互相卡死）。
做法（2D 激光腿 / 身体检测 + 多目标跟踪，ROS leg_tracker / spencer 的简化版）：

1. **聚类**：激光端点中不在静态地图上的点（动态点），按相邻距离 < `cluster_gap_m` 分簇；
   簇宽度在 [min_width, max_width]（一条腿 ~ 0.1 m，一个人 ~ 0.5 m）才算人；
2. **跟踪**：常速度卡尔曼（x, y, vx, vy），最近邻 + 门限关联；连续 `confirm_hits` 帧才确认，
   `max_missed` 帧没看到就删除；
3. **输出**：每个人的位置、速度、预测 `horizon_s` 秒后的位置；
   `crowd_level()`：半径 `crowd_radius_m` 内确认的人数 → 导航策略（0 正常 / 1 慢行 / ≥ 3 原地等待并提示"借过"）；
   `predicted_obstacles()`：把人按预测轨迹画成临时障碍（给规划器，避免从人前面抢行）。

纯 numpy，可单元测试；真机与仿真同一套代码。
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PeopleConfig:
    cluster_gap_m: float = 0.12
    min_width_m: float = 0.05
    max_width_m: float = 0.8
    gate_m: float = 0.5
    confirm_hits: int = 3
    max_missed: int = 5
    process_noise: float = 0.5  # 加速度噪声（m/s²）
    meas_noise_m: float = 0.05
    horizon_s: float = 1.5
    crowd_radius_m: float = 2.0
    static_margin_m: float = 0.12  # 离静态地图障碍这么近的点当作家具


@dataclass
class Track:
    id: int
    x: np.ndarray  # (4,) x, y, vx, vy
    P: np.ndarray  # (4, 4)
    hits: int = 1
    missed: int = 0

    @property
    def confirmed(self) -> bool:
        return self.hits >= 3

    @property
    def xy(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def speed_m_s(self) -> float:
        return float(math.hypot(self.x[2], self.x[3]))

    def predict_xy(self, dt: float) -> tuple[float, float]:
        return float(self.x[0] + self.x[2] * dt), float(self.x[1] + self.x[3] * dt)


def clusters(points_xy: np.ndarray, gap_m: float) -> list[np.ndarray]:
    """按扫描顺序的相邻距离分簇（激光点本来按角度有序）。"""
    pts = np.asarray(points_xy, float)
    if pts.shape[0] == 0:
        return []
    out, start = [], 0
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    for i, di in enumerate(d):
        if di > gap_m:
            out.append(pts[start : i + 1])
            start = i + 1
    out.append(pts[start:])
    return out


class PeopleTracker:
    def __init__(
        self,
        config: PeopleConfig | None = None,
        static_distance: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = config or PeopleConfig()
        self.static_distance = static_distance
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)
        self._last_t: float | None = None

    def detect(
        self, pose_xyyaw: tuple[float, float, float], angles: np.ndarray, ranges: np.ndarray
    ) -> list[tuple[float, float]]:
        """激光 → 人的候选中心（地图系）。"""
        c = self.config
        x0, y0, yaw = pose_xyyaw
        r = np.asarray(ranges, float)
        a = np.asarray(angles, float)
        ok = np.isfinite(r)
        xs = x0 + r[ok] * np.cos(a[ok] + yaw)
        ys = y0 + r[ok] * np.sin(a[ok] + yaw)
        if self.static_distance is not None and xs.size:
            dyn = self.static_distance(xs, ys) > c.static_margin_m
            xs, ys = xs[dyn], ys[dyn]
        out = []
        for cl in clusters(
            np.stack([xs, ys], axis=1) if xs.size else np.zeros((0, 2)), c.cluster_gap_m
        ):
            if cl.shape[0] < 2:
                continue
            width = float(np.linalg.norm(cl[-1] - cl[0]))
            if c.min_width_m <= width <= c.max_width_m:
                out.append((float(cl[:, 0].mean()), float(cl[:, 1].mean())))
        # 两条腿合成一个人：中心距离 < 0.45 m 的候选合并
        merged: list[tuple[float, float]] = []
        for p in out:
            j = next(
                (i for i, q in enumerate(merged) if math.hypot(p[0] - q[0], p[1] - q[1]) < 0.45),
                None,
            )
            if j is None:
                merged.append(p)
            else:
                q = merged[j]
                merged[j] = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
        return merged

    def _predict(self, dt: float) -> None:
        q = self.config.process_noise**2
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        Q = G @ G.T * q
        for t in self.tracks:
            t.x = F @ t.x
            t.P = F @ t.P @ F.T + Q

    def update(self, stamp_s: float, detections: list[tuple[float, float]]) -> list[Track]:
        c = self.config
        dt = 0.1 if self._last_t is None else max(1e-3, stamp_s - self._last_t)
        self._last_t = stamp_s
        self._predict(dt)
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        R = np.eye(2) * c.meas_noise_m**2
        free = list(range(len(detections)))
        # 贪心最近邻（人数少时与匈牙利算法结果基本一致）
        pairs = sorted(
            (
                (math.hypot(t.x[0] - detections[j][0], t.x[1] - detections[j][1]), i, j)
                for i, t in enumerate(self.tracks)
                for j in free
            ),
        )
        used_t: set[int] = set()
        used_d: set[int] = set()
        for d, i, j in pairs:
            if d > c.gate_m or i in used_t or j in used_d:
                continue
            t = self.tracks[i]
            z = np.asarray(detections[j], float)
            S = H @ t.P @ H.T + R
            K = t.P @ H.T @ np.linalg.inv(S)
            t.x = t.x + K @ (z - H @ t.x)
            t.P = (np.eye(4) - K @ H) @ t.P
            t.hits += 1
            t.missed = 0
            used_t.add(i)
            used_d.add(j)
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= c.max_missed]
        for j, det in enumerate(detections):
            if j not in used_d:
                self.tracks.append(
                    Track(
                        next(self._ids),
                        np.array([det[0], det[1], 0.0, 0.0]),
                        np.diag([0.05, 0.05, 1.0, 1.0]),
                    )
                )
        return self.people()

    def step(
        self,
        stamp_s: float,
        pose_xyyaw: tuple[float, float, float],
        angles: np.ndarray,
        ranges: np.ndarray,
    ) -> list[Track]:
        return self.update(stamp_s, self.detect(pose_xyyaw, angles, ranges))

    def people(self) -> list[Track]:
        return [t for t in self.tracks if t.hits >= self.config.confirm_hits]

    def crowd_level(self, robot_xy: tuple[float, float]) -> int:
        """0 = 周围没人；1 = 1 ~ 2 人（慢行、礼让）；2 = ≥ 3 人（原地等待，语音提示借过）。"""
        n = sum(
            1
            for t in self.people()
            if math.hypot(t.x[0] - robot_xy[0], t.x[1] - robot_xy[1]) < self.config.crowd_radius_m
        )
        return 0 if n == 0 else (1 if n < 3 else 2)

    def predicted_obstacles(
        self, pose_xyyaw: tuple[float, float, float], n_beams: int = 360, steps: int = 4
    ) -> tuple[np.ndarray, np.ndarray]:
        """人的当前位置 + 预测轨迹 → 虚拟激光（机体系），给 `ScanAwarePlanner.add_scan`。"""
        angles = np.linspace(-math.pi, math.pi, n_beams, endpoint=False)
        ranges = np.full(n_beams, np.inf)
        x0, y0, yaw = pose_xyyaw
        for t in self.people():
            for k in range(steps + 1):
                px, py = t.predict_xy(self.config.horizon_s * k / max(steps, 1))
                a = (math.atan2(py - y0, px - x0) - yaw + math.pi) % (2 * math.pi) - math.pi
                i = int(round((a + math.pi) / (2 * math.pi) * n_beams)) % n_beams
                ranges[i] = min(ranges[i], math.hypot(px - x0, py - y0))
        return angles, ranges


@dataclass
class CrowdPolicy:
    """人群下的导航策略：按人群等级给出速度倍率与是否语音提示。"""

    slow_scale: float = 0.5
    say_every_s: float = 8.0
    _last_say: float = field(default=-1e9, repr=False)

    def decide(self, level: int, now_s: float) -> tuple[float, str]:
        if level == 0:
            return 1.0, ""
        if level == 1:
            return self.slow_scale, ""
        msg = ""
        if now_s - self._last_say >= self.say_every_s:
            msg = "不好意思，借过一下"
            self._last_say = now_s
        return 0.0, msg
