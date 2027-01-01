"""回环检测（SLAM 方案 S6）：2D 扫描上下文（Scan Context，Kim 2018）候选检索 + ICP 几何验证。

- 描述子：以机器人为中心的极坐标网格（`n_rings` × `n_sectors`），每格取最大距离（或占据）；
  **环键**（ring key，每个环的均值）对旋转不变，用于快速检索；
- 匹配：候选按环键 L2 距离取前 k 个，再对每个候选做"扇区循环移位"的列余弦距离，得到最佳旋转初值；
- 验证：以旋转初值做点到线 ICP，残差 / 匹配点数 / 非退化才接受；
- 排除最近 `exclude_recent` 个关键帧（相邻帧当然相似，不是回环）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from emb_core.types import Pose2D
from emb_mapping.lidar import IcpConfig, icp_point_to_line


@dataclass(frozen=True)
class ScanContextConfig:
    n_rings: int = 20
    n_sectors: int = 60
    max_range_m: float = 8.0
    candidates: int = 5
    max_distance: float = 0.35  # 列余弦距离阈值
    exclude_recent: int = 30
    icp_max_rmse_m: float = 0.06
    icp_min_matches: int = 60


def descriptor(points: np.ndarray, cfg: ScanContextConfig) -> np.ndarray:
    p = np.asarray(points, float)
    d = np.zeros((cfg.n_rings, cfg.n_sectors))
    if len(p) == 0:
        return d
    r = np.hypot(p[:, 0], p[:, 1])
    th = np.arctan2(p[:, 1], p[:, 0])
    ok = r < cfg.max_range_m
    ri = np.minimum((r[ok] / cfg.max_range_m * cfg.n_rings).astype(int), cfg.n_rings - 1)
    si = np.minimum(
        ((th[ok] + math.pi) / (2 * math.pi) * cfg.n_sectors).astype(int), cfg.n_sectors - 1
    )
    np.maximum.at(d, (ri, si), r[ok])
    return d


def ring_key(desc: np.ndarray) -> np.ndarray:
    return desc.mean(axis=1)


def sc_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """最佳扇区移位下的列余弦距离（0 = 相同）。返回 (距离, 移位)。"""
    best, best_s = 2.0, 0
    na = np.linalg.norm(a, axis=0)
    for s in range(a.shape[1]):
        bs = np.roll(b, s, axis=1)
        nb = np.linalg.norm(bs, axis=0)
        valid = (na > 0) & (nb > 0)
        if not valid.any():
            continue
        cos = np.sum(a[:, valid] * bs[:, valid], axis=0) / (na[valid] * nb[valid])
        dist = 1.0 - float(cos.mean())
        if dist < best:
            best, best_s = dist, s
    return best, best_s


@dataclass
class LoopCandidate:
    query: int
    match: int
    sc_distance: float
    relative: Pose2D  # match 坐标系中 query 的位姿
    rmse_m: float
    matches: int


@dataclass
class LoopDetector:
    config: ScanContextConfig = field(default_factory=ScanContextConfig)
    descs: list[np.ndarray] = field(default_factory=list)
    keys: list[np.ndarray] = field(default_factory=list)
    clouds: list[np.ndarray] = field(default_factory=list)

    def add(self, points: np.ndarray) -> int:
        d = descriptor(points, self.config)
        self.descs.append(d)
        self.keys.append(ring_key(d))
        self.clouds.append(np.asarray(points, float))
        return len(self.descs) - 1

    def detect(self, idx: int) -> LoopCandidate | None:
        c = self.config
        n_old = idx - c.exclude_recent
        if n_old <= 0:
            return None
        q = self.keys[idx]
        dk = np.array([np.linalg.norm(self.keys[k] - q) for k in range(n_old)])
        best: LoopCandidate | None = None
        for k in np.argsort(dk)[: c.candidates]:
            k = int(k)
            dist, shift = sc_distance(self.descs[idx], self.descs[k])
            if dist > c.max_distance:
                continue
            # 移位 → 旋转初值：query 相对 match 旋转了 −shift 个扇区
            yaw0 = -shift * 2 * math.pi / c.n_sectors
            res = icp_point_to_line(
                self.clouds[idx],
                self.clouds[k],
                Pose2D(0.0, 0.0, yaw0),
                IcpConfig(max_corr_m=1.0, min_matches=c.icp_min_matches),
            )
            if not res.converged or res.rmse_m > c.icp_max_rmse_m or res.degenerate:
                continue
            cand = LoopCandidate(idx, k, dist, res.pose, res.rmse_m, res.matches)
            if best is None or cand.rmse_m < best.rmse_m:
                best = cand
        return best
