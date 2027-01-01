"""LQR 路径跟踪（控制导航待办 C5，Apollo 横向控制的简化：运动学误差模型）。

误差状态 e = [e_y, ė_y, e_θ, ė_θ]（横向误差、横向误差变化率、航向误差、航向误差变化率），
差速 / 车式运动学在速度 v 下线性化：

    ė_y = v · e_θ,  ė_θ = ω − v · κ_ref

用离散化的双积分形式（x = [e_y, e_θ]，u = ω − v κ_ref）：

    e_y[k+1] = e_y + v dt e_θ + ½ v dt² u
    e_θ[k+1] = e_θ + dt u

- 增益 K 由 DARE 求解，速度节点缓存，节点之间线性插值（精化 R5）；
- 匹配点单调前进：只在上次线段附近搜索（精化 R5，路径自交时不跳段）；
- 前馈：ω_ff = v · κ_preview（预瞄 `preview_s` 秒处的曲率，精化 R5）；
- 限速：|v| ≤ sqrt(a_lat_max / |κ|)（横向加速度约束）+ 接近终点减速；
- 输出 (v, 0, ω)。路径太短 / 离路径太远（> `max_lateral_m`）→ None（交给纯追踪重新接近路径）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.lqr import dlqr


@dataclass(frozen=True)
class LqrTrackerConfig:
    v_ref: float = 0.3
    dt: float = 0.05
    q_lat: float = 4.0
    q_head: float = 1.0
    r: float = 0.5
    a_lat_max: float = 0.4
    w_max: float = 1.2
    approach_dist: float = 0.5
    min_v: float = 0.05
    max_lateral_m: float = 0.6
    # 精化 R5
    search_window: int = 4  # 匹配点每周期最多前进的线段数
    preview_s: float = 0.4  # 曲率预瞄时间
    gain_step: float = 0.05  # 增益表的速度节点间隔（节点之间线性插值）


def _curvature(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """三点外接圆曲率（带符号：左转为正）。"""
    ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    den = ab * bc * ca
    return float(2.0 * cross / den) if den > 1e-12 else 0.0


def _suffix_shift(prev: np.ndarray, cur: np.ndarray, tol: float = 1e-9) -> int | None:
    """cur 是否等于 prev 去掉前 k 个点（k ≥ 0）；是则返回 k，否则 None。"""
    k = len(prev) - len(cur)
    if k < 0 or len(cur) == 0:
        return None
    return k if np.allclose(prev[k:], cur, atol=tol) else None


@dataclass
class LqrTracker:
    config: LqrTrackerConfig = field(default_factory=LqrTrackerConfig)
    _cache: dict[int, np.ndarray] = field(default_factory=dict)
    last: dict[str, float] = field(default_factory=dict)
    _idx: int = 0
    _prev_path: np.ndarray | None = None

    def reset(self) -> None:
        self._idx, self._prev_path = 0, None

    def _gain_at(self, key: int) -> np.ndarray:
        c = self.config
        if key not in self._cache:
            vv, dt = max(key, 1) * c.gain_step, c.dt
            A = np.array([[1.0, vv * dt], [0.0, 1.0]])
            B = np.array([[0.5 * vv * dt * dt], [dt]])
            K, _ = dlqr(A, B, np.diag([c.q_lat, c.q_head]), np.array([[c.r]]))
            self._cache[key] = K
        return self._cache[key]

    def gain(self, v: float) -> np.ndarray:
        """精化 R5：速度节点（gain_step 间隔）之间线性插值，避免分桶取整带来的增益跳变。"""
        s = max(abs(v), self.config.gain_step) / self.config.gain_step
        k0 = int(math.floor(s))
        f = s - k0
        K0 = self._gain_at(k0)
        return K0 if f < 1e-9 else (1 - f) * K0 + f * self._gain_at(k0 + 1)

    def command(
        self,
        pose: tuple[float, float, float],
        vel: tuple[float, float, float],
        path: Sequence[Sequence[float]],
    ) -> tuple[float, float, float] | None:
        c = self.config
        P = np.asarray(path, float)[:, :2]
        if len(P) < 2:
            return None
        x, y, th = pose
        p = np.array([x, y])
        # 精化 R5：匹配点单调前进——只在上次索引附近搜索（路径自交 / 回头时不跳到后面的线段）
        prev = self._prev_path
        shift = _suffix_shift(prev, P) if prev is not None else None
        self._prev_path = P.copy()
        if shift is None:
            # 真正的新路径（重规划 / 换目标）：从全局最近段开始
            self._idx = 0
            lo_i, hi_i = 0, len(P) - 1
        else:
            # 加固 H6：导航器传入的是剩余路径（纯追踪每推进一段前面就少 k 个点）→ 索引减 k 延续，单调匹配才生效
            self._idx = max(0, self._idx - shift)
            # 线段索引 [idx − 1, idx + search_window]（range 右端不含，故 +1）
            lo_i, hi_i = max(0, self._idx - 1), min(len(P) - 1, self._idx + c.search_window + 1)
        best = (math.inf, 0, 0.0)
        for i in range(lo_i, hi_i):
            a, b = P[i], P[i + 1]
            ab = b - a
            L2 = float(ab @ ab)
            t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float((p - a) @ ab) / L2))
            d = float(np.linalg.norm(a + t * ab - p))
            if d < best[0]:
                best = (d, i, t)
        _, i, t = best
        self._idx = i
        a, b = P[i], P[i + 1]
        seg = b - a
        yaw_ref = math.atan2(seg[1], seg[0]) if np.linalg.norm(seg) > 1e-9 else th
        proj = a + t * seg
        # 横向误差：机器人在路径左侧为正
        e_y = -math.sin(yaw_ref) * (x - proj[0]) + math.cos(yaw_ref) * (y - proj[1])
        e_th = math.atan2(math.sin(th - yaw_ref), math.cos(th - yaw_ref))
        if abs(e_y) > c.max_lateral_m:
            return None
        rem = float(np.linalg.norm(b - p)) + float(
            np.linalg.norm(np.diff(P[i + 1 :], axis=0), axis=1).sum()
        )
        v = c.v_ref
        # 限速看投影点与预瞄点两处曲率的较大者（进弯前就减速）；前馈用预瞄点曲率（补偿执行延迟）
        k_here = self._kappa_at(P, i, t, 0.0)
        k_prev = self._kappa_at(P, i, t, abs(float(vel[0])) * c.preview_s)
        k_lim = max(abs(k_here), abs(k_prev))
        if k_lim > 1e-6:
            v = min(v, math.sqrt(c.a_lat_max / k_lim))
        kappa = k_prev
        if rem < c.approach_dist:
            v = min(v, max(c.min_v, c.v_ref * rem / c.approach_dist))
        K = self.gain(v)
        u = -float((K @ np.array([e_y, e_th]))[0])
        w = max(-c.w_max, min(c.w_max, u + v * kappa))
        self.last = {"e_y": e_y, "e_th": e_th, "kappa": kappa, "v": v, "w": w, "seg": float(i)}
        return float(v), 0.0, float(w)

    @staticmethod
    def _kappa_at(P: np.ndarray, i: int, t: float, ahead_m: float) -> float:
        """从投影点（线段 i 的参数 t）沿路径前进 `ahead_m` 处的曲率（所在路点的三点圆）。"""
        if len(P) < 3:
            return 0.0
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        d = (1.0 - t) * seg[i]
        j = i + 1
        while d < ahead_m and j < len(P) - 1:
            d += seg[j]
            j += 1
        j = min(max(j, 1), len(P) - 2)
        return _curvature(P[j - 1], P[j], P[j + 1])
