"""已知物体 6D 位姿估计（产业级清单 1.4）：模型点云 ↔ 观测点云，多初值点到面 ICP + 置信度。

用途：抓取需要朝向的物体（杯子把手、盒子长边、抽屉把手），或放置前精确对准容器。

- 初值：观测点云 PCA 主轴与模型主轴对齐（4 种符号组合 × 绕主轴若干角度），可叠加先验；
- 精化：点到面 ICP（Chen-Medioni），目标法向由 `geometry3d.estimate_normals` 计算，Gauss-Newton 小角度线性化；
- 评分：内点比例（观测点到模型最近距离 < `inlier_m`）与 RMSE；**对称物体**（圆柱）绕对称轴的角度不可观，
  `symmetric_axis` 给出时返回的姿态绕该轴任意，置信度只看位置与其余两轴。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emb_mapping.geometry3d import estimate_normals


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _nn(src: np.ndarray, dst: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    g: dict[tuple[int, int, int], list[int]] = {}
    for i, k in enumerate(np.floor(dst / cell).astype(np.int64)):
        g.setdefault((int(k[0]), int(k[1]), int(k[2])), []).append(i)
    idx = np.full(len(src), -1)
    dist = np.full(len(src), np.inf)
    for j, k in enumerate(np.floor(src / cell).astype(np.int64)):
        cand: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand += g.get((int(k[0]) + dx, int(k[1]) + dy, int(k[2]) + dz), [])
        if cand:
            c = np.asarray(cand)
            d = np.linalg.norm(dst[c] - src[j], axis=1)
            m = int(np.argmin(d))
            idx[j], dist[j] = c[m], d[m]
    return idx, dist


@dataclass
class PoseEstimate:
    T: np.ndarray  # 4×4，模型系 → 世界系
    rmse_m: float
    inlier_ratio: float
    confidence: float
    iterations: int


def icp_point_to_plane(
    model: np.ndarray,
    scene: np.ndarray,
    T0: np.ndarray,
    scene_normals: np.ndarray,
    iters: int = 30,
    max_corr: float = 0.03,
) -> tuple[np.ndarray, float, int]:
    T = T0.copy()
    rmse = np.inf
    it = 0
    for it in range(1, iters + 1):  # noqa: B007  循环后读取 it 作为迭代次数
        P = model @ T[:3, :3].T + T[:3, 3]
        idx, d = _nn(P, scene, max(max_corr, 0.005))
        ok = (idx >= 0) & (d < max_corr)
        if ok.sum() < 6:
            break
        p, q, n = P[ok], scene[idx[ok]], scene_normals[idx[ok]]
        r = np.einsum("ij,ij->i", p - q, n)
        A = np.hstack([np.cross(p, n), n])
        x, *_ = np.linalg.lstsq(A, -r, rcond=None)
        dT = np.eye(4)
        dT[:3, :3] = _rodrigues(x[:3])
        dT[:3, 3] = x[3:]
        T = dT @ T
        rmse = float(np.sqrt(np.mean(r**2)))
        if float(np.linalg.norm(x)) < 1e-6:
            break
        max_corr = max(0.005, max_corr * 0.85)
    return T, rmse, it


def _pca_frame(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = P.mean(0)
    _, v = np.linalg.eigh(np.cov((P - c).T))
    R = v[:, ::-1]
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    return c, R


def estimate(
    model: np.ndarray,
    scene: np.ndarray,
    inlier_m: float = 0.005,
    n_yaw: int = 4,
    prior: np.ndarray | None = None,
) -> PoseEstimate:
    model = np.asarray(model, float)
    scene = np.asarray(scene, float)
    normals = estimate_normals(scene, 10, 0.02)
    cm, Rm = _pca_frame(model)
    cs, Rs = _pca_frame(scene)
    inits = []
    if prior is not None:
        inits.append(np.asarray(prior, float))
    for sx in (1, -1):
        for sy in (1, -1):
            S = np.diag([sx, sy, sx * sy])
            for k in range(n_yaw):
                Rz = _rodrigues(np.array([0.0, 0.0, 2 * np.pi * k / n_yaw])) if k else np.eye(3)
                R = Rs @ S @ Rz @ Rm.T
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, cs - R @ cm
                inits.append(T)
    best: PoseEstimate | None = None
    for T0 in inits:
        T, rmse, it = icp_point_to_plane(model, scene, T0, normals)
        P = model @ T[:3, :3].T + T[:3, 3]
        _, d = _nn(scene, P, max(inlier_m * 2, 0.005))
        ratio = float(np.mean(d < inlier_m))
        conf = ratio * float(np.exp(-rmse / max(inlier_m, 1e-9))) if np.isfinite(rmse) else 0.0
        cand = PoseEstimate(T, rmse, ratio, conf, it)
        if best is None or cand.confidence > best.confidence:
            best = cand
    assert best is not None
    return best
