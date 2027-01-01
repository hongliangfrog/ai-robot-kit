"""3D 物体多目标跟踪（产业级清单 1.4）：检测 → 实例 id 在帧间保持，短时遮挡不丢。

- 状态：每个轨迹 (x, y, z, vx, vy, vz) 常速度卡尔曼（桌面上的物体通常静止，速度过程噪声小）；
- 关联：代价 = 马氏距离（位置）+ λ · 外观距离（颜色直方图 / 类别不一致惩罚），**匈牙利算法**全局最优；
  门限外的不关联；
- 生命周期：tentative（连续命中 `confirm_hits` 次才确认）→ confirmed → lost（`max_missed` 帧未见）→ 删除；
  被遮挡（在相机视锥内但前方有更近的点）时不累计 missed（`occluded` 回调）。
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.assignment import hungarian  # noqa: F401（同时作为本模块公开接口）


@dataclass
class Detection3D:
    position: np.ndarray
    label: str = ""
    feature: np.ndarray | None = None
    score: float = 1.0


@dataclass
class Track3D:
    id: int
    x: np.ndarray
    P: np.ndarray
    label: str
    feature: np.ndarray | None
    hits: int = 1
    missed: int = 0
    state: str = "tentative"


@dataclass
class ObjectTracker:
    gate_m: float = 0.15
    appearance_weight: float = 0.5
    label_penalty: float = 1.0
    confirm_hits: int = 2
    max_missed: int = 15
    process_noise: float = 0.02
    meas_noise: float = 0.01
    tracks: list[Track3D] = field(default_factory=list)
    _ids: itertools.count = field(default_factory=lambda: itertools.count(1))

    def _predict(self, dt: float) -> None:
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        Q = np.diag([1e-5] * 3 + [self.process_noise**2 * dt] * 3)
        for t in self.tracks:
            t.x = F @ t.x
            t.P = F @ t.P @ F.T + Q

    def _cost(self, t: Track3D, d: Detection3D) -> float:
        diff = d.position - t.x[:3]
        S = t.P[:3, :3] + np.eye(3) * self.meas_noise**2
        dist = float(np.linalg.norm(diff))
        if dist > self.gate_m:
            return np.inf
        maha = float(np.sqrt(diff @ np.linalg.solve(S, diff)))
        app = 0.0
        if t.feature is not None and d.feature is not None:
            a, b = np.asarray(t.feature, float), np.asarray(d.feature, float)
            app = 1.0 - float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
        lab = self.label_penalty if (t.label and d.label and t.label != d.label) else 0.0
        return maha + self.appearance_weight * app + lab

    def update(
        self,
        detections: Sequence[Detection3D],
        dt: float = 0.1,
        occluded: Callable[[np.ndarray], bool] | None = None,
    ) -> list[Track3D]:
        self._predict(dt)
        C = (
            np.array([[self._cost(t, d) for d in detections] for t in self.tracks])
            if self.tracks and detections
            else np.zeros((len(self.tracks), len(detections)))
        )
        pairs = hungarian(C) if C.size else []
        used_t, used_d = set(), set()
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        R = np.eye(3) * self.meas_noise**2
        for i, j in pairs:
            if not np.isfinite(C[i, j]):
                continue
            t, d = self.tracks[i], detections[j]
            S = H @ t.P @ H.T + R
            K = t.P @ H.T @ np.linalg.inv(S)
            t.x = t.x + K @ (d.position - H @ t.x)
            t.P = (np.eye(6) - K @ H) @ t.P
            t.hits += 1
            t.missed = 0
            if d.feature is not None:
                t.feature = (
                    d.feature
                    if t.feature is None
                    else 0.8 * np.asarray(t.feature) + 0.2 * np.asarray(d.feature)
                )
            if t.hits >= self.confirm_hits:
                t.state = "confirmed"
            used_t.add(i)
            used_d.add(j)
        for i, t in enumerate(self.tracks):
            if i in used_t:
                continue
            if occluded is not None and occluded(t.x[:3]):
                continue  # 被挡住：不算丢失
            t.missed += 1
            if t.missed > 2:
                t.state = "lost" if t.state == "confirmed" else t.state
        self.tracks = [
            t
            for t in self.tracks
            if t.missed <= self.max_missed and not (t.state == "tentative" and t.missed > 1)
        ]
        for j, d in enumerate(detections):
            if j not in used_d:
                self.tracks.append(
                    Track3D(
                        next(self._ids),
                        np.concatenate([d.position, np.zeros(3)]),
                        np.diag([self.meas_noise**2] * 3 + [0.01] * 3),
                        d.label,
                        d.feature,
                    )
                )
        return [t for t in self.tracks if t.state == "confirmed"]
