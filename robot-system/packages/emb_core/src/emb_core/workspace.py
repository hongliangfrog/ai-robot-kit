"""手臂可达空间（迭代 v51）：关节空间均匀采样 → 底盘系 TCP 点云 → 按高度分层的可达半径表 + 体素占据。

用途：
- 操作前停靠：给定物体在底盘系的位置，`is_reachable` 快速判定（比逐次 IK 快几个数量级）；
- 产品文档：各台面高度下，手臂能够到的水平距离（`reach_table` → 用户手册 / 场地勘测）；
- 硬件评审：改了连杆长度 / 基座高度，对比可达空间变化。

纯正运动学，确定性（固定随机种子），不依赖仿真。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ReachMap:
    side: str
    voxel_m: float
    occupied: set[tuple[int, int, int]] = field(default_factory=set)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def _key(self, p: np.ndarray) -> tuple[int, int, int]:
        k = np.floor(np.asarray(p, float) / self.voxel_m).astype(int)
        return (int(k[0]), int(k[1]), int(k[2]))

    def is_reachable(self, p_chassis: Any, dilate: int = 1) -> bool:
        """点（底盘系）落在已采样可达体素附近（±dilate 格）即视为可达。粗判，最终以 IK 为准。"""
        kx, ky, kz = self._key(np.asarray(p_chassis, float))
        r = range(-dilate, dilate + 1)
        return any((kx + i, ky + j, kz + k) in self.occupied for i in r for j in r for k in r)

    def reach_table(self, heights_m: list[float], band_m: float = 0.02) -> list[dict[str, float]]:
        """各高度（±band）下，TCP 到底盘中心的水平距离范围 [min, max]，以及正前方最远距离。"""
        out = []
        for h in heights_m:
            m = np.abs(self.points[:, 2] - h) <= band_m
            if not m.any():
                out.append(
                    {
                        "height_m": h,
                        "min_m": float("nan"),
                        "max_m": float("nan"),
                        "front_max_m": float("nan"),
                    }
                )
                continue
            p = self.points[m]
            d = np.hypot(p[:, 0], p[:, 1])
            ym = float(np.median(p[:, 1]))  # 该臂的中线（左臂 y > 0，右臂 y < 0）
            front = p[(np.abs(p[:, 1] - ym) < 0.08) & (p[:, 0] > 0)]
            out.append(
                {
                    "height_m": h,
                    "min_m": round(float(d.min()), 3),
                    "max_m": round(float(d.max()), 3),
                    "front_max_m": round(float(front[:, 0].max()), 3)
                    if len(front)
                    else float("nan"),
                }
            )
        return out


def shared_region(left: ReachMap, right: ReachMap) -> ReachMap:
    """双臂协作区（迭代 v53）：两臂可达体素的交集。点云取落在交集里的左臂采样点。"""
    if left.voxel_m != right.voxel_m:
        raise ValueError("两个 ReachMap 的体素尺寸不同")
    occ = left.occupied & right.occupied
    pts = np.array([p for p in left.points if left._key(p) in occ]) if occ else np.zeros((0, 3))
    return ReachMap("both", left.voxel_m, occ, pts)


def bimanual_reachable(left: ReachMap, right: ReachMap, center: Any, half_width_m: float) -> bool:
    """物体中心 ± 半宽（沿底盘 y 方向）的两个抓取点分别被左 / 右臂覆盖（双臂搬运的前置判断）。"""
    c = np.asarray(center, float)
    return left.is_reachable(c + np.array([0.0, half_width_m, 0.0])) and right.is_reachable(
        c - np.array([0.0, half_width_m, 0.0])
    )


def sample_reach(
    chain: Any,
    lower: np.ndarray,
    upper: np.ndarray,
    side: str = "",
    n: int = 20000,
    voxel_m: float = 0.02,
    seed: int = 0,
) -> ReachMap:
    """关节空间均匀采样 `n` 组角度（固定种子），正运动学得到 TCP 点云。`chain` 需从底盘系起算。"""
    rng = np.random.default_rng(seed)
    q = rng.uniform(np.asarray(lower, float), np.asarray(upper, float), size=(n, len(lower)))
    pts = np.array([chain.forward(qi).translation_m for qi in q])
    rm = ReachMap(side, voxel_m, points=pts)
    rm.occupied = {rm._key(p) for p in pts}
    return rm


def from_spec(spec: Any, side: str, n: int = 20000, voxel_m: float = 0.02) -> ReachMap:
    """由硬件描述（`emb_core.hardware.HardwareSpec`）直接构造。"""
    lo = np.array([j.lower for j in spec.arm_joints])
    hi = np.array([j.upper for j in spec.arm_joints])
    return sample_reach(spec.arm_chain(side, from_chassis=True), lo, hi, side, n, voxel_m)
