"""Hybrid A*（控制导航待办 P1，Dolgov 2008 / Nav2 Smac Hybrid-A*）：满足最小转弯半径的全局规划。

用于差速 / 车式底盘，或全向底盘希望"车头朝前走"的场景（相机朝向行进方向）。

- 状态 (x, y, θ)，θ 离散为 `headings` 个区间；每格 (ix, iy, iθ) 只保留代价最小的连续状态；
- 运动基元：前进（可选后退）× 转向 {−1, −½, 0, ½, 1}·κ_max 的圆弧，弧长 ≈ `step_cells` 个栅格；
- 代价：弧长 × (1 + 障碍距离惩罚) + 转向惩罚 + 换向惩罚 + 后退惩罚；
- 启发式：max(无障碍 Dubins 距离, 有障碍的 2D Dijkstra 距离)（后者从目标出发算一次，处理死胡同）；
- 解析扩展：每隔 `analytic_every` 次扩展尝试从当前节点到目标的 Dubins 曲线，无碰撞即直接连上；
- 碰撞检查：点在膨胀地图上（膨胀半径 = 机器人外接圆半径，与 `GridPlanner` 一致）。

返回 `PlannedPath`（路点稠密，含朝向的额外字段 `poses`），与 `GridPlanner.plan` 接口兼容。
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.errors import PlanningError
from emb_mapping import dubins
from emb_mapping.occupancy import OccupancyGrid
from emb_mapping.planning import PlannedPath


@dataclass(frozen=True)
class HybridConfig:
    min_turn_radius_m: float = 0.4
    headings: int = 72
    step_cells: float = 1.6
    allow_reverse: bool = False
    reverse_penalty: float = 2.0
    change_dir_penalty: float = 1.0
    steer_penalty: float = 0.2
    clearance_m: float = 0.25
    clearance_weight: float = 1.5
    analytic_every: int = 10
    max_expansions: int = 200_000
    goal_tol_m: float = 0.1
    goal_yaw_tol_rad: float = 0.2


@dataclass(frozen=True)
class HybridPath(PlannedPath):
    poses: tuple[tuple[float, float, float], ...] = ()


def _dijkstra(occ: np.ndarray, gx: int, gy: int) -> np.ndarray:
    """从目标出发的 8 邻域最短距离（栅格单位；障碍 = inf）。"""
    h, w = occ.shape
    dist = np.full((h, w), np.inf)
    dist[gy, gx] = 0.0
    pq = [(0.0, gx, gy)]
    nb = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)),
        (-1, 1, math.sqrt(2)),
        (-1, -1, math.sqrt(2)),
    ]
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist[y, x]:
            continue
        for dx, dy, c in nb:
            jx, jy = x + dx, y + dy
            if 0 <= jx < w and 0 <= jy < h and not occ[jy, jx]:
                nd = d + c
                if nd < dist[jy, jx]:
                    dist[jy, jx] = nd
                    heapq.heappush(pq, (nd, jx, jy))
    return dist


class HybridAStar:
    def __init__(self, inflated: OccupancyGrid, config: HybridConfig | None = None) -> None:
        self.g = inflated
        self.c = config or HybridConfig()
        self.occ = inflated.grid.astype(bool)
        d = inflated.distance_field_m()
        self.penalty = np.clip(1.0 - d / max(self.c.clearance_m, 1e-6), 0.0, 1.0)

    def _free(self, x: float, y: float) -> bool:
        ix, iy = self.g.world_to_cell(x, y)
        return self.g.in_bounds(ix, iy) and not self.occ[iy, ix]

    def _free_poses(self, pts: Sequence[tuple[float, float, float]]) -> bool:
        return all(self._free(p[0], p[1]) for p in pts)

    def _key(self, x: float, y: float, th: float) -> tuple[int, int, int]:
        ix, iy = self.g.world_to_cell(x, y)
        it = int(round((th % (2 * math.pi)) / (2 * math.pi) * self.c.headings)) % self.c.headings
        return ix, iy, it

    def plan(self, start: Sequence[float], goal: Sequence[float]) -> HybridPath:
        c, g = self.c, self.g
        res = g.resolution_m
        s = (float(start[0]), float(start[1]), float(start[2]) if len(start) > 2 else 0.0)
        e = (float(goal[0]), float(goal[1]), float(goal[2]) if len(goal) > 2 else 0.0)
        if not self._free(s[0], s[1]):
            raise PlanningError(f"起点 {s[:2]} 在障碍（膨胀后）内")
        if not self._free(e[0], e[1]):
            raise PlanningError(f"目标 {e[:2]} 在障碍（膨胀后）内")
        gx, gy = g.world_to_cell(e[0], e[1])
        h2d = _dijkstra(self.occ, gx, gy) * res
        r = c.min_turn_radius_m
        step = c.step_cells * res
        kmax = 1.0 / r
        steers = [-kmax, -0.5 * kmax, 0.0, 0.5 * kmax, kmax]
        dirs = [1.0, -1.0] if c.allow_reverse else [1.0]

        def heur(x: float, y: float, th: float) -> float:
            ix, iy = g.world_to_cell(x, y)
            hd = h2d[iy, ix] if g.in_bounds(ix, iy) else np.inf
            dl, _ = dubins.shortest((x, y, th), e, r)
            return max(float(hd), dl if math.isfinite(dl) else 0.0)

        h0 = heur(*s)
        if not math.isfinite(h0):
            raise PlanningError(f"从 {s[:2]} 到 {e[:2]} 没有可行路径（目标不可达）")
        # 节点：key → (g, pose, parent_key, 方向, 到达该节点的中间点)
        nodes: dict[
            tuple[int, int, int],
            tuple[
                float,
                tuple[float, float, float],
                tuple[int, int, int] | None,
                float,
                list[tuple[float, float, float]],
            ],
        ] = {}
        k0 = self._key(*s)
        nodes[k0] = (0.0, s, None, 1.0, [])
        pq: list[tuple[float, float, tuple[int, int, int]]] = [(h0, 0.0, k0)]
        closed: set[tuple[int, int, int]] = set()
        expansions = 0
        final: tuple[tuple[int, int, int], list[tuple[float, float, float]]] | None = None
        while pq:
            _, gc, k = heapq.heappop(pq)
            if k in closed:
                continue
            closed.add(k)
            expansions += 1
            if expansions > c.max_expansions:
                break
            _, pose, _, pdir, _ = nodes[k]
            x, y, th = pose
            dgoal = math.hypot(e[0] - x, e[1] - y)
            dyaw = abs(math.atan2(math.sin(e[2] - th), math.cos(e[2] - th)))
            if dgoal < c.goal_tol_m and dyaw < c.goal_yaw_tol_rad:
                final = (k, [])
                break
            if expansions % c.analytic_every == 0 or dgoal < 4 * r:
                L, word = dubins.shortest(pose, e, r)
                if math.isfinite(L):
                    pts = dubins.sample(pose, word, r, res * 0.5)
                    if self._free_poses(pts):
                        final = (k, pts[1:])
                        break
            for dr in dirs:
                for kap in steers:
                    # 圆弧前向积分（分 3 小步检查碰撞）
                    px, py, pth = x, y, th
                    seg: list[tuple[float, float, float]] = []
                    ok = True
                    for _ in range(3):
                        ds = dr * step / 3
                        if abs(kap) < 1e-9:
                            px += ds * math.cos(pth)
                            py += ds * math.sin(pth)
                        else:
                            nth = pth + ds * kap
                            px += (math.sin(nth) - math.sin(pth)) / kap
                            py += (-math.cos(nth) + math.cos(pth)) / kap
                            pth = nth
                        if not self._free(px, py):
                            ok = False
                            break
                        seg.append((px, py, math.atan2(math.sin(pth), math.cos(pth))))
                    if not ok:
                        continue
                    nk = self._key(px, py, pth)
                    if nk in closed:
                        continue
                    ix, iy = g.world_to_cell(px, py)
                    cost = step * (1.0 + c.clearance_weight * float(self.penalty[iy, ix]))
                    cost += c.steer_penalty * step * abs(kap) * r
                    if dr < 0:
                        cost *= c.reverse_penalty
                    if dr != pdir:
                        cost += c.change_dir_penalty
                    ng = gc + cost
                    if nk not in nodes or ng < nodes[nk][0]:
                        nodes[nk] = (ng, seg[-1], k, dr, seg)
                        hh = heur(*seg[-1])
                        if math.isfinite(hh):
                            heapq.heappush(pq, (ng + hh, ng, nk))
        if final is None:
            raise PlanningError(
                f"Hybrid A*：从 {s[:2]} 到 {e[:2]} 没有满足转弯半径的路径（扩展 {expansions}）"
            )
        k_end, tail = final
        chain: list[tuple[float, float, float]] = list(tail[::-1])
        kk: tuple[int, int, int] | None = k_end
        while kk is not None:
            _, pose, parent, _, seg = nodes[kk]
            chain.extend(seg[::-1] if seg else [pose])
            kk = parent
        chain.reverse()
        if chain[0][:2] != s[:2]:
            chain.insert(0, s)
        # 去掉重复点
        poses = [chain[0]]
        for p in chain[1:]:
            if math.hypot(p[0] - poses[-1][0], p[1] - poses[-1][1]) > 1e-6:
                poses.append(p)
        way = tuple((p[0], p[1]) for p in poses)
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(way, way[1:]))
        return HybridPath(way, len(way), length, expansions, tuple(poses))
