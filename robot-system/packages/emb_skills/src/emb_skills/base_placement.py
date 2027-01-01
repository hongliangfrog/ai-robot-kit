"""底盘选位 / 逆可达性（产业级清单 1.6）：要抓桌上某个物体，底盘停在哪最好？

移动操作的常见失败是"到了但够不着"或"够得着但姿态别扭（快奇异 / 贴近限位）"。做法（Vahrenkamp 2013 的简化版）：

1. **离线**：`ReachabilityMap.build(chain, lo, hi)` 在手臂基座系里采样关节空间，统计每个 3D 体素里末端能到达的
   样本数与平均可操作度 → 可达性分数（0 ~ 1）；
2. **在线**：给目标点 p（世界系），在目标周围环形区域采样底盘位姿 (x, y, θ)（面向目标），
   对每个候选：p 变换到手臂基座系 → 查可达性分数；再乘以代价地图可通行性、离目标距离偏好；
3. 返回最优若干候选（导航去最优，失败换下一个）。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from emb_core.kinematics import KinematicChain


@dataclass
class ReachabilityMap:
    resolution_m: float = 0.03
    scores: dict[tuple[int, int, int], float] = field(default_factory=dict)

    @staticmethod
    def build(
        chain: KinematicChain,
        lo: np.ndarray,
        hi: np.ndarray,
        samples: int = 20000,
        resolution_m: float = 0.03,
        seed: int = 0,
    ) -> ReachabilityMap:
        from emb_core.ik_dls import jacobian, manipulability

        rng = np.random.default_rng(seed)
        cnt: dict[tuple[int, int, int], int] = {}
        man: dict[tuple[int, int, int], float] = {}
        for _ in range(samples):
            q = rng.uniform(lo, hi)
            p = chain.tcp_position_m(q)
            fx, fy, fz = (int(v) for v in np.floor(p / resolution_m))
            k = (fx, fy, fz)
            w = manipulability(jacobian(chain, q, True))
            cnt[k] = cnt.get(k, 0) + 1
            man[k] = man.get(k, 0.0) + w
        if not cnt:
            return ReachabilityMap(resolution_m)
        cmax = max(cnt.values())
        wmax = max(man[k] / cnt[k] for k in cnt) or 1.0
        sc = {k: 0.5 * cnt[k] / cmax + 0.5 * (man[k] / cnt[k]) / wmax for k in cnt}
        return ReachabilityMap(resolution_m, sc)

    def score(self, p_base: np.ndarray) -> float:
        k = tuple(int(v) for v in np.floor(np.asarray(p_base, float) / self.resolution_m))
        return float(self.scores.get(k, 0.0))  # type: ignore[arg-type]


@dataclass
class PlacementCandidate:
    x: float
    y: float
    yaw: float
    score: float
    reach: float


def candidates(
    target_xyz: np.ndarray,
    rmap: ReachabilityMap,
    T_base_arm: np.ndarray,
    free: Callable[[float, float], bool],
    radii_m: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65),
    n_angles: int = 24,
    preferred_m: float = 0.45,
    top_k: int = 5,
) -> list[PlacementCandidate]:
    """`T_base_arm`：手臂基座在底盘系的位姿（4×4）；`free(x, y)`：该底盘位置是否可停（代价地图）。"""
    t = np.asarray(target_xyz, float)
    T_arm_base = np.linalg.inv(np.asarray(T_base_arm, float))
    out: list[PlacementCandidate] = []
    for r in radii_m:
        for k in range(n_angles):
            ang = 2 * math.pi * k / n_angles
            x, y = t[0] + r * math.cos(ang), t[1] + r * math.sin(ang)
            if not free(x, y):
                continue
            yaw = math.atan2(t[1] - y, t[0] - x)  # 面向目标
            c, s = math.cos(yaw), math.sin(yaw)
            p_base = np.array(
                [c * (t[0] - x) + s * (t[1] - y), -s * (t[0] - x) + c * (t[1] - y), t[2], 1.0]
            )
            p_arm = (T_arm_base @ p_base)[:3]
            reach = rmap.score(p_arm)
            if reach <= 0:
                continue
            score = reach * math.exp(-((r - preferred_m) ** 2) / (2 * 0.15**2))
            out.append(PlacementCandidate(x, y, yaw, score, reach))
    return sorted(out, key=lambda c_: -c_.score)[:top_k]
