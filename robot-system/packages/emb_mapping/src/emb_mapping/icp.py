"""2D 点到线 ICP（SLAM 方案 S3）：激光扫描匹配前端。

点到线（PL-ICP，Censi 2008）比点到点收敛快、对平面（墙）更准：
- 参考点云预先算每个点的法向（相邻点 PCA）；
- 每次迭代：源点变换 → 网格哈希最近邻（O(N)，不依赖 scipy）→ 距离门限剔除 → 线性化求解 3 自由度增量
  （最小化 Σ w·(nᵀ(R p + t − q))²，Huber 权重）；
- 收敛：增量 < 阈值；输出变换、内点比例、平均残差、**协方差**（(JᵀWJ)⁻¹·σ²，给位姿图当信息矩阵）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IcpConfig:
    max_iter: int = 30
    max_corr_m: float = 0.3  # 对应点最大距离（逐步收紧到 min_corr_m）
    min_corr_m: float = 0.08
    huber_m: float = 0.05
    eps_xy: float = 1e-4
    eps_th: float = 1e-4
    cell_m: float = 0.2
    min_inliers: int = 20


@dataclass
class IcpResult:
    T: np.ndarray  # 3x3 齐次（ref ← src）
    converged: bool
    iterations: int
    inlier_ratio: float
    rmse_m: float
    cov: np.ndarray  # 3x3（x, y, θ）

    @property
    def xyt(self) -> tuple[float, float, float]:
        return float(self.T[0, 2]), float(self.T[1, 2]), math.atan2(self.T[1, 0], self.T[0, 0])


def se2(x: float, y: float, th: float) -> np.ndarray:
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def scan_to_points(angles: np.ndarray, ranges: np.ndarray, max_range: float = 8.0) -> np.ndarray:
    r = np.asarray(ranges, float)
    a = np.asarray(angles, float)
    ok = np.isfinite(r) & (r > 0.05) & (r < max_range)
    return np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], axis=1)


def normals(points: np.ndarray, k: int = 5) -> np.ndarray:
    """按扫描顺序相邻 k 个点做 PCA 求法向（激光点天然有序；乱序点云请先按角度排序）。"""
    p = np.asarray(points, float)
    n = len(p)
    out = np.zeros_like(p)
    h = k // 2
    for i in range(n):
        seg = p[max(0, i - h) : min(n, i + h + 1)]
        if len(seg) < 3:
            out[i] = (0.0, 0.0)
            continue
        c = seg - seg.mean(axis=0)
        w, v = np.linalg.eigh(c.T @ c)
        out[i] = v[:, 0]
    return out


class GridIndex:
    """网格哈希近邻：只在相邻 3×3 格里找。"""

    def __init__(self, points: np.ndarray, cell: float) -> None:
        self.p = np.asarray(points, float)
        self.cell = float(cell)
        self.cells: dict[tuple[int, int], list[int]] = {}
        for i, (x, y) in enumerate(self.p):
            self.cells.setdefault(
                (int(math.floor(x / cell)), int(math.floor(y / cell))), []
            ).append(i)

    def nearest(self, q: np.ndarray, max_d: float) -> tuple[np.ndarray, np.ndarray]:
        idx = np.full(len(q), -1)
        dist = np.full(len(q), np.inf)
        r = max(1, int(math.ceil(max_d / self.cell)))
        for j, (x, y) in enumerate(q):
            cx, cy = int(math.floor(x / self.cell)), int(math.floor(y / self.cell))
            best, bd = -1, max_d * max_d
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for i in self.cells.get((cx + dx, cy + dy), ()):
                        d = (self.p[i, 0] - x) ** 2 + (self.p[i, 1] - y) ** 2
                        if d < bd:
                            best, bd = i, d
            if best >= 0:
                idx[j], dist[j] = best, math.sqrt(bd)
        return idx, dist


def icp(
    src: np.ndarray,
    ref: np.ndarray,
    init: np.ndarray | None = None,
    config: IcpConfig | None = None,
    ref_normals: np.ndarray | None = None,
) -> IcpResult:
    c = config or IcpConfig()
    s = np.asarray(src, float)
    r = np.asarray(ref, float)
    T = np.eye(3) if init is None else np.asarray(init, float).copy()
    if len(s) < c.min_inliers or len(r) < c.min_inliers:
        return IcpResult(T, False, 0, 0.0, np.inf, np.eye(3) * 1e3)
    nr = normals(r) if ref_normals is None else np.asarray(ref_normals, float)
    index = GridIndex(r, c.cell_m)
    conv, it, ratio, rmse = False, 0, 0.0, np.inf
    H = np.eye(3) * 1e-6
    for it in range(1, c.max_iter + 1):
        corr = max(c.min_corr_m, c.max_corr_m * (1 - it / c.max_iter))
        p = s @ T[:2, :2].T + T[:2, 2]
        idx, dist = index.nearest(p, corr)
        ok = idx >= 0
        ok &= np.linalg.norm(nr[np.maximum(idx, 0)], axis=1) > 0.5
        n_in = int(ok.sum())
        ratio = n_in / len(s)
        if n_in < c.min_inliers:
            break
        q, n, pp = r[idx[ok]], nr[idx[ok]], p[ok]
        e = np.einsum("ij,ij->i", n, pp - q)  # 点到线距离
        w = np.where(np.abs(e) <= c.huber_m, 1.0, c.huber_m / np.maximum(np.abs(e), 1e-12))
        # 线性化：∂e/∂(tx, ty, θ) = [nx, ny, n · (J p)]，J p = (−py, px)
        J = np.stack([n[:, 0], n[:, 1], n[:, 0] * (-pp[:, 1]) + n[:, 1] * pp[:, 0]], axis=1)
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ e
        try:
            dx = -np.linalg.solve(H + np.eye(3) * 1e-9, g)
        except np.linalg.LinAlgError:
            break
        T = se2(dx[0], dx[1], dx[2]) @ T
        rmse = float(np.sqrt(np.mean(e**2)))
        if abs(dx[0]) < c.eps_xy and abs(dx[1]) < c.eps_xy and abs(dx[2]) < c.eps_th:
            conv = True
            break
    sigma2 = max(rmse, 0.01) ** 2
    try:
        cov = np.linalg.inv(H + np.eye(3) * 1e-9) * sigma2
    except np.linalg.LinAlgError:
        cov = np.eye(3) * 1e3
    return IcpResult(T, conv, it, ratio, rmse, cov)
