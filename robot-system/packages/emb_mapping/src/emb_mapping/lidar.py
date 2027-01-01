"""激光前端（SLAM 方案 S3）：运动畸变校正、点到线 ICP、退化检测。

- `to_points(angles, ranges)`：极坐标 → 机体系点；
- `deskew(angles, ranges, twist, scan_time_s)`：扫描期间机器人在动（0.1 s 转一圈，底盘 0.3 m/s 时一圈内移动 3 cm），
  按每个点的采集时刻用匀速模型把它变换回扫描结束时刻的坐标系；
- `icp_point_to_line(src, dst, init)`：PL-ICP（Censi 2008）—— 源点到目标点所在局部直线的距离，
  高斯-牛顿求 (x, y, θ)，Huber 核抑制外点，最大对应距离逐步收紧；
- 退化检测：Hessian `JᵀJ` 的最小特征值 / 最大特征值 < `degenerate_ratio` → 在对应方向退化（长走廊沿走廊方向），
  结果里给出退化方向，融合时只采纳非退化方向（`constrained_info`）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from emb_core.types import Pose2D


def to_points(angles: np.ndarray, ranges: np.ndarray, max_range: float = 30.0) -> np.ndarray:
    r = np.asarray(ranges, float)
    a = np.asarray(angles, float)
    ok = np.isfinite(r) & (r > 0.02) & (r < max_range)
    return np.column_stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])])


def transform(points: np.ndarray, pose: Pose2D) -> np.ndarray:
    c, s = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
    p = np.asarray(points, float)
    return np.column_stack(
        [c * p[:, 0] - s * p[:, 1] + pose.x_m, s * p[:, 0] + c * p[:, 1] + pose.y_m]
    )


def deskew(
    angles: np.ndarray,
    ranges: np.ndarray,
    twist: tuple[float, float, float],
    scan_time_s: float = 0.1,
    ccw: bool = True,
) -> np.ndarray:
    """匀速模型去畸变：twist = (vx, vy, wz)（机体系）。返回扫描结束时刻坐标系下的点。"""
    a = np.asarray(angles, float)
    r = np.asarray(ranges, float)
    ok = np.isfinite(r) & (r > 0.02)
    order = np.argsort(a) if ccw else np.argsort(-a)
    t = np.empty_like(a)
    t[order] = np.linspace(0.0, scan_time_s, len(a))
    dt = scan_time_s - t  # 该点离扫描结束还有多久
    vx, vy, wz = twist
    pts = []
    for ai, ri, dti in zip(a[ok], r[ok], dt[ok]):
        # 采集时刻机体相对结束时刻机体的位姿 = 结束位姿⁻¹，近似为 −twist·dt
        th = -wz * dti
        tx, ty = -vx * dti, -vy * dti
        px, py = ri * math.cos(ai), ri * math.sin(ai)
        c, s = math.cos(th), math.sin(th)
        pts.append((c * px - s * py + tx, s * px + c * py + ty))
    return np.asarray(pts, float).reshape(-1, 2)


@dataclass(frozen=True)
class IcpConfig:
    max_iterations: int = 30
    max_corr_m: float = 0.5
    min_corr_m: float = 0.1
    huber_m: float = 0.05
    converge_eps: float = 1e-5
    degenerate_ratio: float = 0.02
    min_matches: int = 20


@dataclass
class IcpResult:
    pose: Pose2D
    converged: bool
    rmse_m: float
    matches: int
    info: np.ndarray  # 3×3 信息矩阵（JᵀWJ / σ²）
    degenerate: bool
    degenerate_dir: np.ndarray | None  # 退化方向（3 维单位向量，状态空间）
    iterations: int

    def constrained_info(self) -> np.ndarray:
        """去掉退化方向后的信息矩阵（融合时用，避免把没有约束的方向当成"很确定"）。"""
        if not self.degenerate or self.degenerate_dir is None:
            return self.info
        d = self.degenerate_dir.reshape(3, 1)
        P = np.eye(3) - d @ d.T
        return P @ self.info @ P


def _normals(dst: np.ndarray, k: int = 5) -> np.ndarray:
    """目标点的局部法向（k 近邻 PCA），全部向量化：

    - 近邻：分块计算距离矩阵 + argpartition（每块 ≤ 1024 行，内存 O(1024·N)，不是 O(N²)）；
    - PCA：2×2 协方差的最小特征向量有闭式解（不逐点调用 eigh）。
    旧实现逐点循环 + eigh，1000 点约 0.2 s，是 SLAM 前端的主要耗时。"""
    P = np.asarray(dst, float)
    n = len(P)
    if n == 0:
        return np.zeros((0, 2))
    kk = min(k + 1, n)
    # k 近邻：网格候选（格长取点间距中位数的 3 倍，通常覆盖 k 个近邻）；候选不足 kk 的点回退到分块全量
    step = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1))) if n > 1 else 0.05
    g = GridIndex(P, max(3.0 * step, 1e-3))
    C = g.candidates(P)
    valid = C >= 0
    d2 = np.where(valid, ((P[np.maximum(C, 0)] - P[:, None, :]) ** 2).sum(-1), np.inf)
    nb = np.empty((n, kk), dtype=np.int64)
    enough = valid.sum(axis=1) >= kk
    if C.shape[1] >= kk and enough.any():
        part = np.argpartition(d2[enough], kk - 1, axis=1)[:, :kk]
        nb[enough] = np.take_along_axis(C[enough], part, axis=1)
    for s_i in np.nonzero(~enough)[0]:  # 稀疏区域：全量求（很少）
        dd = ((P - P[s_i]) ** 2).sum(-1)
        nb[s_i] = np.argpartition(dd, kk - 1)[:kk]
    Q = P[nb]  # (n, kk, 2)
    Q = Q - Q.mean(axis=1, keepdims=True)
    sxx = (Q[..., 0] ** 2).sum(1)
    syy = (Q[..., 1] ** 2).sum(1)
    sxy = (Q[..., 0] * Q[..., 1]).sum(1)
    # 对称 2×2 矩阵 [[a, b], [b, c]] 最小特征值 λ = (a + c)/2 − sqrt(((a − c)/2)² + b²)，特征向量 (b, λ − a) 或 (λ − c, b)
    half = (sxx - syy) / 2
    lam = (sxx + syy) / 2 - np.sqrt(half**2 + sxy**2)
    v1 = np.stack([sxy, lam - sxx], axis=1)
    v2 = np.stack([lam - syy, sxy], axis=1)
    use1 = np.linalg.norm(v1, axis=1) >= np.linalg.norm(v2, axis=1)
    v = np.where(use1[:, None], v1, v2)
    nv = np.linalg.norm(v, axis=1, keepdims=True)
    out = np.where(nv > 1e-12, v / np.maximum(nv, 1e-12), np.array([[1.0, 0.0]]))
    return out


class GridIndex:
    """二维点的均匀网格索引（向量化构建与查询），给 ICP 的最近邻与 k 近邻用。

    构建：点按网格键排序，记录每个非空格的 [起点, 终点)；查询：3×3 邻格的候选拼成定长矩阵（不足补 −1），
    一次 numpy 运算求最近。复杂度 O(N log N) 构建、O(M · 9·密度) 查询，与总点数无关。"""

    def __init__(self, pts: np.ndarray, cell: float) -> None:
        self.P = np.asarray(pts, float)
        self.cell = float(cell)
        k = np.floor(self.P / self.cell).astype(np.int64)
        self.k0 = k.min(axis=0) - 1 if len(k) else np.zeros(2, np.int64)
        k = k - self.k0
        self.W = int(k[:, 1].max()) + 3 if len(k) else 3
        lin = k[:, 0] * self.W + k[:, 1]
        self.order = np.argsort(lin, kind="stable")
        self.lin_sorted = lin[self.order]
        self.cells, self.start, self.count = np.unique(
            self.lin_sorted, return_index=True, return_counts=True
        )
        self.max_per_cell = int(self.count.max()) if len(self.count) else 0

    def candidates(self, q: np.ndarray) -> np.ndarray:
        """每个查询点 3×3 邻格内的候选点索引矩阵 (M, 9·max_per_cell)，空位为 −1。"""
        Q = np.asarray(q, float)
        kq = np.floor(Q / self.cell).astype(np.int64) - self.k0
        cols = []
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                lin = (kq[:, 0] + ox) * self.W + (kq[:, 1] + oy)
                pos = np.searchsorted(self.cells, lin)
                pos = np.clip(pos, 0, max(len(self.cells) - 1, 0))
                hit = (
                    (len(self.cells) > 0) & (self.cells[pos] == lin)
                    if len(self.cells)
                    else np.zeros(len(Q), bool)
                )
                st = np.where(hit, self.start[pos], 0)
                ct = np.where(hit, self.count[pos], 0)
                for r in range(self.max_per_cell):
                    cols.append(
                        np.where(r < ct, self.order[np.minimum(st + r, len(self.order) - 1)], -1)
                    )
        return np.stack(cols, axis=1) if cols else np.full((len(Q), 0), -1)


def _nearest(src: np.ndarray, dst: np.ndarray, cell: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """网格近邻（3×3 邻格内的最近点）：返回 (索引, 距离)，邻格内没有点 → (−1, inf)。语义与旧的哈希实现一致，
    但全部向量化（旧实现逐点 Python 循环）。"""
    S = np.asarray(src, float)
    D = np.asarray(dst, float)
    idx = np.full(len(S), -1)
    dist = np.full(len(S), np.inf)
    if len(S) == 0 or len(D) == 0:
        return idx, dist
    g = GridIndex(D, cell)
    C = g.candidates(S)
    if C.shape[1] == 0:
        return idx, dist
    valid = C >= 0
    d2 = np.where(valid, ((D[np.maximum(C, 0)] - S[:, None, :]) ** 2).sum(-1), np.inf)
    j = d2.argmin(axis=1)
    best = d2[np.arange(len(S)), j]
    ok = np.isfinite(best)
    idx[ok] = C[np.arange(len(S)), j][ok]
    dist[ok] = np.sqrt(best[ok])
    return idx, dist


def icp_point_to_line(
    src: np.ndarray,
    dst: np.ndarray,
    init: Pose2D | None = None,
    config: IcpConfig | None = None,
    dst_normals: np.ndarray | None = None,
) -> IcpResult:
    """求 pose 使 transform(src, pose) 与 dst 对齐（src 在 pose 坐标系中，dst 在参考系中）。"""
    c = config or IcpConfig()
    x = np.array([0.0, 0.0, 0.0]) if init is None else np.array([init.x_m, init.y_m, init.yaw_rad])
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    nrm = _normals(dst) if dst_normals is None else dst_normals
    H = np.zeros((3, 3))
    rmse, n_match, it, converged = math.inf, 0, 0, False
    max_corr = c.max_corr_m
    for it in range(1, c.max_iterations + 1):  # noqa: B007  循环后读取 it 作为迭代次数
        cs, sn = math.cos(x[2]), math.sin(x[2])
        p = np.column_stack(
            [cs * src[:, 0] - sn * src[:, 1] + x[0], sn * src[:, 0] + cs * src[:, 1] + x[1]]
        )
        idx, dist = _nearest(p, dst, cell=max(max_corr, 0.05))
        ok = (idx >= 0) & (dist < max_corr)
        n_match = int(ok.sum())
        if n_match < c.min_matches:
            break
        q, nq, ps, sp = dst[idx[ok]], nrm[idx[ok]], p[ok], src[ok]
        e = np.einsum("ij,ij->i", ps - q, nq)  # 点到线距离
        # d(p)/dθ = [−sin θ·x − cos θ·y, cos θ·x − sin θ·y]
        dpdth = np.column_stack([-sn * sp[:, 0] - cs * sp[:, 1], cs * sp[:, 0] - sn * sp[:, 1]])
        J = np.column_stack([nq[:, 0], nq[:, 1], np.einsum("ij,ij->i", dpdth, nq)])
        w = np.where(np.abs(e) <= c.huber_m, 1.0, c.huber_m / np.maximum(np.abs(e), 1e-12))
        H = (J * w[:, None]).T @ J
        g = (J * w[:, None]).T @ e
        try:
            dx = -np.linalg.solve(H + 1e-9 * np.eye(3), g)
        except np.linalg.LinAlgError:
            break
        x = x + dx
        rmse = float(math.sqrt(np.mean(e**2)))
        max_corr = max(c.min_corr_m, max_corr * 0.8)
        if float(np.linalg.norm(dx)) < c.converge_eps:
            converged = True
            break
    sigma2 = max(rmse, 0.01) ** 2 if math.isfinite(rmse) else 1.0
    info = H / sigma2
    ev, evec = np.linalg.eigh(H + 1e-12 * np.eye(3)) if n_match else (np.zeros(3), np.eye(3))
    ratio = float(ev[0] / max(ev[-1], 1e-12)) if n_match else 0.0
    degen = n_match >= c.min_matches and ratio < c.degenerate_ratio
    return IcpResult(
        Pose2D(float(x[0]), float(x[1]), float(x[2])),
        converged and n_match >= c.min_matches,
        rmse,
        n_match,
        info,
        degen,
        evec[:, 0] if degen else None,
        it,
    )
