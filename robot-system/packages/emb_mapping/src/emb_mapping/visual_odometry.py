"""RGB-D 视觉里程计（SLAM 方案 S4）：激光退化（长走廊、玻璃墙）时的第二条相对运动来源。

流水线（ORB-SLAM / RTAB-Map RGB-D 前端的精简版，纯 numpy）：
1. 角点：Harris 响应 + 非极大值抑制，按网格均匀分布（每格最多 k 个，避免都挤在纹理强的地方）；
2. 描述子：角点周围 `patch`×`patch` 灰度块，去均值 + 归一化（NCC 描述子）；
3. 匹配：互相最近邻 + 比值检验；
4. 3D-3D：两帧匹配点按深度反投影到相机系 → RANSAC（3 点）+ Umeyama 刚体对齐；
5. 输出相对位姿 T_prev_curr（4×4）、内点数、内点 RMSE；内点不足 → 失败（不给错误约束）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emb_mapping.trajectory import umeyama


@dataclass(frozen=True)
class VoConfig:
    max_corners: int = 400
    grid: int = 8
    patch: int = 9
    harris_k: float = 0.04
    ratio: float = 0.85
    max_disp_px: float = 80.0  # 相邻帧像素位移上界（30 fps 下约对应 0.5 m/s 平移 / 60°/s 转动）
    ransac_iters: int = 200
    inlier_m: float = 0.03
    min_inliers: int = 20
    min_depth_m: float = 0.2
    max_depth_m: float = 6.0


def gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, float)
    return a if a.ndim == 2 else a[..., :3] @ np.array([0.299, 0.587, 0.114])


def _box(a: np.ndarray, r: int) -> np.ndarray:
    k = 2 * r + 1
    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def corners(img: np.ndarray, cfg: VoConfig) -> np.ndarray:
    g = gray(img)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2
    gy[1:-1, :] = (g[2:, :] - g[:-2, :]) / 2
    sxx, syy, sxy = _box(gx * gx, 2), _box(gy * gy, 2), _box(gx * gy, 2)
    R = sxx * syy - sxy * sxy - cfg.harris_k * (sxx + syy) ** 2
    h, w = g.shape
    m = cfg.patch // 2 + 2
    R[:m], R[-m:], R[:, :m], R[:, -m:] = 0, 0, 0, 0
    # 3×3 非极大值抑制
    loc = np.ones_like(R, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                loc &= np.roll(np.roll(R, dy, 0), dx, 1) <= R
    loc &= 0.01 * max(float(R.max()), 1e-12) < R
    ys, xs = np.nonzero(loc)
    if len(xs) == 0:
        return np.zeros((0, 2), int)
    per = max(1, cfg.max_corners // (cfg.grid * cfg.grid))
    cell = (ys * cfg.grid // h) * cfg.grid + (xs * cfg.grid // w)
    out = []
    for c in np.unique(cell):
        sel = np.nonzero(cell == c)[0]
        top = sel[np.argsort(-R[ys[sel], xs[sel]])[:per]]
        out += [(xs[i], ys[i]) for i in top]
    return np.asarray(out, int)


def describe(img: np.ndarray, pts: np.ndarray, patch: int) -> np.ndarray:
    g = gray(img)
    r = patch // 2
    d = (
        np.stack([g[y - r : y + r + 1, x - r : x + r + 1].ravel() for x, y in pts])
        if len(pts)
        else np.zeros((0, patch * patch))
    )
    d = d - d.mean(axis=1, keepdims=True)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return d / np.maximum(n, 1e-9)


def match(
    d1: np.ndarray,
    d2: np.ndarray,
    ratio: float,
    p1: np.ndarray | None = None,
    p2: np.ndarray | None = None,
    max_disp_px: float | None = None,
) -> np.ndarray:
    """NCC 双向最近 + 比率测试；给出像素坐标时再做**运动一致性**过滤：

    - `max_disp_px`：位移超过它的匹配丢弃（相邻帧运动有上界，重复纹理的误匹配往往跨很远）；
    - 像素位移的中位数 ± 3·MAD 之外的匹配丢弃（相邻帧大部分点的像素位移相近；深度差异大时 MAD 会变宽，不会误删）。
    重复纹理（地砖、书架、网格布）上只靠外观会有 20~30% 误匹配，后面的 RANSAC 能兜住但内点率低、耗时长。"""
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    s = d1 @ d2.T  # NCC 相似度（越大越像）
    dist = 1.0 - s
    i12 = np.argmin(dist, axis=1)
    i21 = np.argmin(dist, axis=0)
    part = np.partition(dist, 1, axis=1)
    good = (i21[i12] == np.arange(len(d1))) & (part[:, 0] < ratio * part[:, 1])
    idx = np.nonzero(good)[0]
    m = np.column_stack([idx, i12[idx]])
    if p1 is None or p2 is None or len(m) == 0:
        return m
    d = np.asarray(p2, float)[m[:, 1]] - np.asarray(p1, float)[m[:, 0]]
    keep = np.ones(len(m), bool)
    if max_disp_px is not None:
        keep &= np.linalg.norm(d, axis=1) <= max_disp_px
    if keep.sum() >= 5:
        med = np.median(d[keep], axis=0)
        mad = np.median(np.abs(d[keep] - med), axis=0)
        tol = 3.0 * 1.4826 * np.maximum(mad, 1.0)  # MAD → σ；至少 ±4.4 px（量化噪声）
        keep &= np.all(np.abs(d - med) <= tol, axis=1)
    return m[keep]


def backproject(
    pts: np.ndarray, depth: np.ndarray, K: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = K
    z = np.asarray(depth, float)[pts[:, 1], pts[:, 0]]
    ok = np.isfinite(z) & (z > 0)
    p = np.column_stack([(pts[:, 0] - cx) / fx * z, (pts[:, 1] - cy) / fy * z, z])
    return p, ok


@dataclass
class VoResult:
    T: np.ndarray
    ok: bool
    inliers: int
    rmse_m: float
    matches: int


def ransac_rigid(
    P: np.ndarray, Q: np.ndarray, cfg: VoConfig, rng: np.random.Generator | None = None
) -> VoResult:
    """求 T 使 Q ≈ T·P（3D-3D）。"""
    rng = rng or np.random.default_rng(0)
    n = len(P)
    best_in = np.zeros(n, bool)
    if n < 3:
        return VoResult(np.eye(4), False, 0, float("inf"), n)
    for _ in range(cfg.ransac_iters):
        s = rng.choice(n, 3, replace=False)
        T, _ = umeyama(P[s], Q[s])
        r = np.linalg.norm((P @ T[:3, :3].T + T[:3, 3]) - Q, axis=1)
        inl = r < cfg.inlier_m
        if inl.sum() > best_in.sum():
            best_in = inl
    if best_in.sum() < max(3, cfg.min_inliers):
        return VoResult(np.eye(4), False, int(best_in.sum()), float("inf"), n)
    T, _ = umeyama(P[best_in], Q[best_in])
    r = np.linalg.norm((P[best_in] @ T[:3, :3].T + T[:3, 3]) - Q[best_in], axis=1)
    return VoResult(T, True, int(best_in.sum()), float(np.sqrt(np.mean(r**2))), n)


class RgbdOdometry:
    """逐帧：`step(color, depth, K)` → 上一帧相机系中当前帧的位姿（T_prev_curr）。"""

    def __init__(self, config: VoConfig | None = None) -> None:
        self.config = config or VoConfig()
        self._prev: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # (点, 描述子, 3D)

    def step(
        self, color: np.ndarray, depth: np.ndarray, K: tuple[float, float, float, float]
    ) -> VoResult | None:
        c = self.config
        pts = corners(color, c)
        desc = describe(color, pts, c.patch)
        p3, ok = backproject(pts, depth, K)
        z = p3[:, 2]
        ok &= (z > c.min_depth_m) & (z < c.max_depth_m)
        pts, desc, p3 = pts[ok], desc[ok], p3[ok]
        prev, self._prev = self._prev, (pts, desc, p3)
        if prev is None:
            return None
        m = match(prev[1], desc, c.ratio, prev[0], pts, c.max_disp_px)
        if len(m) < c.min_inliers:
            return VoResult(np.eye(4), False, 0, float("inf"), len(m))
        # T_prev_curr：curr 点变换到 prev 系  →  prev ≈ T · curr
        return ransac_rigid(p3[m[:, 1]], prev[2][m[:, 0]], c)
