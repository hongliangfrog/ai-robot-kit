"""全局路径规划（ADR-0020）：膨胀栅格上的 A*（8 邻域）+ 离障碍距离代价 + 视线剪枝。

与 Nav2 的 NavFn / Smac 2D 同一类方法：
- 在按机器人半径膨胀后的栅格上把机器人当作点；
- 代价 = 路径长度 + `clearance_weight` × 靠近障碍的惩罚（距离小于 `clearance_m` 时线性增加），
  让路径走在通道中间而不是贴着家具；
- 输出路径再做视线剪枝（Theta* 风格的后处理），得到少量折线路点，交给路径跟踪控制器。

起点落在膨胀区内（机器人贴着家具停靠）时，先在 `start_escape_m` 半径内找最近的空闲栅格。
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.errors import PlanningError
from emb_mapping.occupancy import OccupancyGrid

_NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


@dataclass(frozen=True)
class PlannerConfig:
    robot_radius_m: float = 0.30
    clearance_m: float = 0.25  # 离障碍（膨胀后）小于该距离时加惩罚
    clearance_weight: float = 2.0
    start_escape_m: float = 0.3
    goal_escape_m: float = 0.0  # 目标在障碍内时是否就近替换（0 = 不替换，直接报错）
    max_expansions: int = 400_000


@dataclass(frozen=True)
class PlannedPath:
    waypoints_xy_m: tuple[tuple[float, float], ...]  # 剪枝后的折线（含起终点）
    raw_cells: int  # A* 原始路径栅格数
    length_m: float
    expansions: int


class GridPlanner:
    """在固定地图上反复规划（膨胀和距离场只算一次）。"""

    def __init__(self, grid: OccupancyGrid, config: PlannerConfig | None = None) -> None:
        self.config = config or PlannerConfig()
        self.base = grid
        self.inflated = grid.inflate(self.config.robot_radius_m)
        dist = self.inflated.distance_field_m()
        c = self.config
        penalty = np.clip(1.0 - dist / max(c.clearance_m, 1e-6), 0.0, 1.0)
        self._cell_cost = 1.0 + c.clearance_weight * penalty
        self._occ = self.inflated.grid.astype(bool)

    # ---------------------------------------------------------------- 查询

    def is_free(self, x_m: float, y_m: float) -> bool:
        return self.inflated.is_free(x_m, y_m)

    def segment_free(self, a: Sequence[float], b: Sequence[float]) -> bool:
        """两点连线在膨胀地图中是否无碰撞（按半个栅格步长采样）。"""
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        n = max(2, int(math.hypot(bx - ax, by - ay) / (0.5 * self.inflated.resolution_m)) + 1)
        for t in np.linspace(0.0, 1.0, n):
            if not self.inflated.is_free(ax + t * (bx - ax), ay + t * (by - ay)):
                return False
        return True

    def _nearest_free(self, ix: int, iy: int, radius_m: float) -> tuple[int, int] | None:
        r = int(math.ceil(radius_m / self.inflated.resolution_m))
        best: tuple[int, int] | None = None
        best_d = math.inf
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                jx, jy = ix + dx, iy + dy
                if self.inflated.in_bounds(jx, jy) and not self._occ[jy, jx]:
                    d = dx * dx + dy * dy
                    if d < best_d:
                        best, best_d = (jx, jy), d
        return best

    # ---------------------------------------------------------------- 规划

    def plan(self, start_xy: Sequence[float], goal_xy: Sequence[float]) -> PlannedPath:
        g = self.inflated
        c = self.config
        sx, sy = g.world_to_cell(float(start_xy[0]), float(start_xy[1]))
        gx, gy = g.world_to_cell(float(goal_xy[0]), float(goal_xy[1]))
        if not g.in_bounds(sx, sy):
            raise PlanningError(f"起点 {tuple(start_xy)} 在地图外")
        if not g.in_bounds(gx, gy):
            raise PlanningError(f"目标 {tuple(goal_xy)} 在地图外")
        if self._occ[sy, sx]:
            free = self._nearest_free(sx, sy, c.start_escape_m)
            if free is None:
                raise PlanningError(
                    f"起点 {tuple(start_xy)} 附近 {c.start_escape_m} m 内没有空闲区域"
                )
            sx, sy = free
        if self._occ[gy, gx]:
            free = self._nearest_free(gx, gy, c.goal_escape_m) if c.goal_escape_m > 0 else None
            if free is None:
                raise PlanningError(f"目标 {tuple(goal_xy)} 在障碍（膨胀后）内")
            gx, gy = free

        h, w = g.shape
        INF = math.inf
        cost = np.full((h, w), INF)
        parent = np.full((h, w, 2), -1, dtype=np.int32)
        closed = np.zeros((h, w), dtype=bool)
        cost[sy, sx] = 0.0

        def heur(ix: int, iy: int) -> float:
            dx, dy = abs(ix - gx), abs(iy - gy)
            return (dx + dy) + (math.sqrt(2.0) - 2.0) * min(dx, dy)

        heap: list[tuple[float, float, int, int]] = [(heur(sx, sy), 0.0, sx, sy)]
        expansions = 0
        found = False
        while heap:
            _, gc, ix, iy = heapq.heappop(heap)
            if closed[iy, ix]:
                continue
            closed[iy, ix] = True
            expansions += 1
            if (ix, iy) == (gx, gy):
                found = True
                break
            if expansions > c.max_expansions:
                break
            for dx, dy in _NEIGHBORS:
                jx, jy = ix + dx, iy + dy
                if not (0 <= jx < w and 0 <= jy < h) or self._occ[jy, jx] or closed[jy, jx]:
                    continue
                if dx and dy and (self._occ[iy, jx] or self._occ[jy, ix]):
                    continue  # 不允许斜穿障碍角
                step = (
                    (math.sqrt(2.0) if dx and dy else 1.0)
                    * 0.5
                    * (self._cell_cost[iy, ix] + self._cell_cost[jy, jx])
                )
                ng = gc + step
                if ng < cost[jy, jx]:
                    cost[jy, jx] = ng
                    parent[jy, jx] = (ix, iy)
                    heapq.heappush(heap, (ng + heur(jx, jy), ng, jx, jy))
        if not found:
            raise PlanningError(
                f"从 {tuple(start_xy)} 到 {tuple(goal_xy)} 没有可行路径（扩展 {expansions} 个栅格）"
            )

        cells = [(gx, gy)]
        while cells[-1] != (sx, sy):
            px, py = parent[cells[-1][1], cells[-1][0]]
            cells.append((int(px), int(py)))
        cells.reverse()
        pts = [g.cell_to_world(ix, iy) for ix, iy in cells]
        # 首尾用真实起终点（栅格中心有半个栅格的量化误差）
        pts[0] = (float(start_xy[0]), float(start_xy[1])) if self.is_free(*start_xy) else pts[0]
        pts[-1] = (float(goal_xy[0]), float(goal_xy[1])) if self.is_free(*goal_xy) else pts[-1]
        way = self._shortcut(pts)
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(way, way[1:]))
        return PlannedPath(tuple(way), len(cells), length, expansions)

    def _shortcut(self, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """视线剪枝：从当前点尽量连到最远的可直达点。"""
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.segment_free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out
