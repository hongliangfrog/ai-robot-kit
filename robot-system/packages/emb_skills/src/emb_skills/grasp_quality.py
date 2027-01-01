"""抓取质量与放置稳定性（产业级清单 1.6）。

**两指抓取（平行夹爪）**：接触点 c1、c2，接触法向 n1、n2（指向物体内部），摩擦系数 μ：
- 对跖性（antipodal）：连线 c2−c1 与 n1 的夹角、与 −n2 的夹角都在摩擦锥内（≤ atan μ）→ 力闭合（Nguyen 1988）；
- 质量分：摩擦锥余量 + 抓取中心离物体质心的距离（越近力矩越小）+ 开口宽度与夹爪行程的余量；
- `sample_antipodal(points, normals)`：在物体点云上采样对跖抓取对（Dex-Net 候选生成的解析版）。

**放置稳定性**：物体放到支撑面上时，质心投影在支撑多边形内（凸包，留边距），且支撑面倾角 < 摩擦角。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GripperSpec2F:
    max_width_m: float = 0.08
    min_width_m: float = 0.005
    finger_depth_m: float = 0.02
    mu: float = 0.5


@dataclass
class GraspPair:
    c1: np.ndarray
    c2: np.ndarray
    width_m: float
    cone_margin_rad: float
    com_dist_m: float
    score: float

    @property
    def center(self) -> np.ndarray:
        out: np.ndarray = (self.c1 + self.c2) / 2
        return out

    @property
    def axis(self) -> np.ndarray:
        d = self.c2 - self.c1
        out: np.ndarray = d / max(float(np.linalg.norm(d)), 1e-12)
        return out


def antipodal(c1: np.ndarray, n1: np.ndarray, c2: np.ndarray, n2: np.ndarray, mu: float) -> float:
    """摩擦锥余量（弧度，> 0 为力闭合）。n 为指向物体内部的法向。"""
    d = np.asarray(c2, float) - np.asarray(c1, float)
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return -math.pi
    d /= L
    half = math.atan(mu)
    a1 = math.acos(max(-1.0, min(1.0, float(d @ n1))))
    a2 = math.acos(max(-1.0, min(1.0, float(-d @ n2))))
    return half - max(a1, a2)


def score_pair(
    c1: np.ndarray,
    n1: np.ndarray,
    c2: np.ndarray,
    n2: np.ndarray,
    com: np.ndarray,
    g: GripperSpec2F,
) -> GraspPair | None:
    w = float(np.linalg.norm(np.asarray(c2) - np.asarray(c1)))
    if not (g.min_width_m <= w <= g.max_width_m):
        return None
    m = antipodal(c1, n1, c2, n2, g.mu)
    if m <= 0:
        return None
    ctr = (np.asarray(c1) + np.asarray(c2)) / 2
    dcom = float(np.linalg.norm(ctr - np.asarray(com)))
    width_margin = min(w - g.min_width_m, g.max_width_m - w) / g.max_width_m
    score = 1.0 * m / math.atan(g.mu) + 0.5 * math.exp(-dcom / 0.02) + 0.3 * width_margin
    return GraspPair(np.asarray(c1, float), np.asarray(c2, float), w, m, dcom, score)


def sample_antipodal(
    points: np.ndarray,
    normals_out: np.ndarray,
    g: GripperSpec2F | None = None,
    n_samples: int = 300,
    seed: int = 0,
    top_k: int = 10,
) -> list[GraspPair]:
    """`normals_out`：点云的**外**法向（估计法向后朝外翻转）。沿 −n1 方向射线找对面的点。"""
    g = g or GripperSpec2F()
    P = np.asarray(points, float)
    N = np.asarray(normals_out, float)
    com = P.mean(0)
    rng = np.random.default_rng(seed)
    out: list[GraspPair] = []
    for i in rng.choice(len(P), min(n_samples, len(P)), replace=False):
        c1, n1_in = P[i], -N[i]
        v = P - c1
        t = v @ n1_in
        perp = np.linalg.norm(v - np.outer(t, n1_in), axis=1)
        cand = np.nonzero((t > g.min_width_m) & (t < g.max_width_m) & (perp < 0.004))[0]
        if len(cand) == 0:
            continue
        j = cand[np.argmax(t[cand])]
        pr = score_pair(c1, n1_in, P[j], -N[j], com, g)
        if pr is not None:
            out.append(pr)
    out.sort(key=lambda p: -p.score)
    # 去重：中心距离 < 1 cm 且轴向相近的只留一个
    uniq: list[GraspPair] = []
    for p in out:
        if all(
            np.linalg.norm(p.center - u.center) > 0.01 or abs(float(p.axis @ u.axis)) < 0.95
            for u in uniq
        ):
            uniq.append(p)
        if len(uniq) >= top_k:
            break
    return uniq


def _convex_hull(P: np.ndarray) -> np.ndarray:
    pts = sorted(map(tuple, np.asarray(P, float)))
    if len(pts) <= 2:
        return np.asarray(pts)

    def cross(o: tuple[float, ...], a: tuple[float, ...], b: tuple[float, ...]) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[tuple[float, ...]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, ...]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1])


def placement_stable(
    contact_xy: np.ndarray,
    com_xy: np.ndarray,
    margin_m: float = 0.005,
    surface_tilt_rad: float = 0.0,
    mu: float = 0.5,
) -> tuple[bool, float]:
    """(是否稳定, 质心到支撑多边形边界的距离，负 = 在外面)。"""
    H = _convex_hull(np.asarray(contact_xy, float))
    if len(H) < 3 or surface_tilt_rad > math.atan(mu):
        return False, -1.0
    p = np.asarray(com_xy, float)
    dmin = math.inf
    inside = True
    for a, b in zip(H, np.roll(H, -1, axis=0)):
        e = b - a
        cr = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
        if cr < 0:
            inside = False
        t = max(0.0, min(1.0, float((p - a) @ e / max(float(e @ e), 1e-12))))
        dmin = min(dmin, float(np.linalg.norm(p - (a + t * e))))
    d = dmin if inside else -dmin
    return d >= margin_m, d
