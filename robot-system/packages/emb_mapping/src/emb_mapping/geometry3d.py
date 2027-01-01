"""点云基础几何（产业级清单 1.4，PCL / Open3D 常用算子的 numpy 实现）。

- `voxel_downsample(P, size)`：体素下采样（每格取质心）；
- `estimate_normals(P, k)`：k 近邻 PCA 法向（栅格哈希近邻，O(N)）；
- `ransac_plane(P, thresh, iters)`：RANSAC 平面 + 最小二乘精化，返回 (n, d, 内点)，n·p + d = 0；
- `euclidean_clusters(P, tol, min_size)`：欧氏聚类（体素连通域），用于分离桌面上的物体；
- `obb(P)`：PCA 有向包围盒（中心、轴、半长），抓取与放置用。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


def voxel_downsample(P: np.ndarray, size: float) -> np.ndarray:
    P = np.asarray(P, float)
    if len(P) == 0:
        return P
    keys = np.floor(P / size).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = int(inv.max()) + 1
    out = np.zeros((n, P.shape[1]))
    np.add.at(out, inv, P)
    cnt = np.bincount(inv, minlength=n)[:, None]
    return out / cnt


def _grid(P: np.ndarray, cell: float) -> dict[tuple[int, int, int], list[int]]:
    g: dict[tuple[int, int, int], list[int]] = {}
    for i, k in enumerate(np.floor(P / cell).astype(np.int64)):
        g.setdefault((int(k[0]), int(k[1]), int(k[2])), []).append(i)
    return g


def _neighbors(g: dict, key: tuple[int, int, int]) -> list[int]:
    out: list[int] = []
    x, y, z = key
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                out += g.get((x + dx, y + dy, z + dz), [])
    return out


def estimate_normals(P: np.ndarray, k: int = 10, radius: float = 0.05) -> np.ndarray:
    P = np.asarray(P, float)
    g = _grid(P, radius)
    keys = np.floor(P / radius).astype(np.int64)
    N = np.zeros_like(P)
    for i, key in enumerate(keys):
        idx = np.asarray(_neighbors(g, (int(key[0]), int(key[1]), int(key[2]))))
        if len(idx) < 3:
            N[i] = [0, 0, 1]
            continue
        d = np.linalg.norm(P[idx] - P[i], axis=1)
        nb = P[idx[np.argsort(d)[:k]]]
        c = nb - nb.mean(0)
        _, v = np.linalg.eigh(c.T @ c)
        n = v[:, 0]
        N[i] = n if n[2] >= 0 else -n  # 统一朝上（相机在上方看桌面时的约定）
    return N


def ransac_plane(
    P: np.ndarray,
    thresh: float = 0.01,
    iters: int = 200,
    seed: int = 0,
    normal_hint: np.ndarray | None = None,
    max_angle_rad: float = 0.35,
) -> tuple[np.ndarray, float, np.ndarray]:
    P = np.asarray(P, float)
    rng = np.random.default_rng(seed)
    best_in = np.zeros(len(P), bool)
    best = (np.array([0.0, 0.0, 1.0]), 0.0)
    if len(P) < 3:
        return best[0], best[1], best_in
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(n))
        if ln < 1e-9:
            continue
        n /= ln
        if normal_hint is not None and abs(float(n @ normal_hint)) < np.cos(max_angle_rad):
            continue
        d = -float(n @ a)
        inl = np.abs(P @ n + d) < thresh
        if inl.sum() > best_in.sum():
            best_in, best = inl, (n, d)
    if best_in.sum() >= 3:
        Q = P[best_in]
        c = Q.mean(0)
        _, v = np.linalg.eigh((Q - c).T @ (Q - c))
        n = v[:, 0]
        if normal_hint is not None and float(n @ normal_hint) < 0:
            n = -n
        d = -float(n @ c)
        best_in = np.abs(P @ n + d) < thresh
        best = (n, d)
    return best[0], best[1], best_in


def euclidean_clusters(
    P: np.ndarray, tol: float = 0.02, min_size: int = 20, max_size: int = 100000
) -> list[np.ndarray]:
    """返回每个簇的点索引数组（从大到小）。"""
    P = np.asarray(P, float)
    g = _grid(P, tol)
    seen = np.zeros(len(P), bool)
    keys = np.floor(P / tol).astype(np.int64)
    out = []
    for s in range(len(P)):
        if seen[s]:
            continue
        q, members = deque([s]), [s]
        seen[s] = True
        while q:
            i = q.popleft()
            k = keys[i]
            for j in _neighbors(g, (int(k[0]), int(k[1]), int(k[2]))):
                if not seen[j] and float(np.linalg.norm(P[j] - P[i])) <= tol:
                    seen[j] = True
                    q.append(j)
                    members.append(j)
        if min_size <= len(members) <= max_size:
            out.append(np.asarray(members))
    return sorted(out, key=len, reverse=True)


@dataclass
class Obb:
    center: np.ndarray
    axes: np.ndarray  # 3×3，列为主轴（第 0 列最长）
    half: np.ndarray  # 半长（与轴对应）


def obb(P: np.ndarray) -> Obb:
    P = np.asarray(P, float)
    c = P.mean(0)
    _, v = np.linalg.eigh(np.cov((P - c).T))
    axes = v[:, ::-1]  # 从大到小
    if np.linalg.det(axes) < 0:
        axes[:, 2] = -axes[:, 2]
    local = (P - c) @ axes
    lo, hi = local.min(0), local.max(0)
    mid = (lo + hi) / 2
    return Obb(c + axes @ mid, axes, (hi - lo) / 2)
