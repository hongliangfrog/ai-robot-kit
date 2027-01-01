"""D* Lite（控制导航待办 P2，Koenig & Likhachev 2002）：障碍变化时的增量重规划。

    ds = DStarLite(occ_bool, start=(ix, iy), goal=(gx, gy))
    path = ds.plan()                       # [(ix, iy), ...]
    ds.move_to(new_start)                  # 机器人前进
    ds.update_cells([(ix, iy, True), ...]) # 新发现障碍 / 障碍消失
    path = ds.plan()                       # 只重算受影响的节点

8 邻域、斜向不穿角。代价：直行 1、斜行 √2，可选每格代价乘子 `cell_cost`（≥ 1，离障碍越近越大）。
`expansions` 统计每次 plan 的扩展数（增量重规划应明显少于从头 A*）。
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable

import numpy as np

_NB = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
INF = math.inf


class DStarLite:
    def __init__(
        self,
        occ: np.ndarray,
        start: tuple[int, int],
        goal: tuple[int, int],
        cell_cost: np.ndarray | None = None,
    ) -> None:
        self.occ = np.asarray(occ, bool).copy()
        self.h, self.w = self.occ.shape
        self.cc = (
            np.ones(self.occ.shape)
            if cell_cost is None
            else np.maximum(np.asarray(cell_cost, float), 1.0)
        )
        self.s_start, self.s_goal = start, goal
        self.s_last = start
        self.km = 0.0
        self.g = np.full(self.occ.shape, INF)
        self.rhs = np.full(self.occ.shape, INF)
        self.rhs[goal[1], goal[0]] = 0.0
        self.U: list[tuple[tuple[float, float], tuple[int, int]]] = []
        self._in: dict[tuple[int, int], tuple[float, float]] = {}
        self._push(goal)
        self.expansions = 0

    # ---------------------------------------------------------------- 基础

    def _hf(self, a: tuple[int, int], b: tuple[int, int]) -> float:
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)

    def _key(self, s: tuple[int, int]) -> tuple[float, float]:
        m = min(self.g[s[1], s[0]], self.rhs[s[1], s[0]])
        return (m + self._hf(self.s_start, s) + self.km, m)

    def _push(self, s: tuple[int, int]) -> None:
        k = self._key(s)
        self._in[s] = k
        heapq.heappush(self.U, (k, s))

    def _cost(self, a: tuple[int, int], b: tuple[int, int]) -> float:
        if self.occ[a[1], a[0]] or self.occ[b[1], b[0]]:
            return INF
        dx, dy = b[0] - a[0], b[1] - a[1]
        if dx and dy and (self.occ[a[1], b[0]] or self.occ[b[1], a[0]]):
            return INF
        return (
            (math.sqrt(2) if dx and dy else 1.0) * 0.5 * (self.cc[a[1], a[0]] + self.cc[b[1], b[0]])
        )

    def _succ(self, s: tuple[int, int]) -> Iterable[tuple[int, int]]:
        for dx, dy in _NB:
            x, y = s[0] + dx, s[1] + dy
            if 0 <= x < self.w and 0 <= y < self.h:
                yield (x, y)

    def _update_vertex(self, u: tuple[int, int]) -> None:
        if u != self.s_goal:
            best = INF
            for s in self._succ(u):
                c = self._cost(u, s)
                if c < INF:
                    best = min(best, c + self.g[s[1], s[0]])
            self.rhs[u[1], u[0]] = best
        self._in.pop(u, None)
        if self.g[u[1], u[0]] != self.rhs[u[1], u[0]]:
            self._push(u)

    def _top(self) -> tuple[tuple[float, float], tuple[int, int]] | None:
        while self.U:
            k, s = self.U[0]
            if self._in.get(s) == k:
                return k, s
            heapq.heappop(self.U)  # 过期条目（懒删除）
        return None

    def _compute(self, max_expansions: int = 2_000_000) -> None:
        n = 0
        while True:
            top = self._top()
            if top is None:
                break
            k_old, u = top
            ks = self._key(self.s_start)
            sx, sy = self.s_start
            if not (k_old < ks or self.rhs[sy, sx] != self.g[sy, sx]):
                break
            n += 1
            if n > max_expansions:
                break
            k_new = self._key(u)
            if k_old < k_new:
                self._in[u] = k_new
                heapq.heappush(self.U, (k_new, u))
                continue
            heapq.heappop(self.U)
            self._in.pop(u, None)
            gu, ru = self.g[u[1], u[0]], self.rhs[u[1], u[0]]
            if gu > ru:
                self.g[u[1], u[0]] = ru
                for s in self._succ(u):
                    self._update_vertex(s)
            else:
                self.g[u[1], u[0]] = INF
                self._update_vertex(u)
                for s in self._succ(u):
                    self._update_vertex(s)
        self.expansions = n

    # ---------------------------------------------------------------- 接口

    def move_to(self, s: tuple[int, int]) -> None:
        self.km += self._hf(self.s_last, s)
        self.s_last = s
        self.s_start = s

    def update_cells(self, changes: Iterable[tuple[int, int, bool]]) -> int:
        """[(ix, iy, 是否障碍)]；返回实际变化的格数。"""
        changed = []
        for x, y, blocked in changes:
            if 0 <= x < self.w and 0 <= y < self.h and bool(self.occ[y, x]) != bool(blocked):
                self.occ[y, x] = bool(blocked)
                changed.append((x, y))
        for c in changed:
            self._update_vertex(c)
            for s in self._succ(c):
                self._update_vertex(s)
        return len(changed)

    def plan(self) -> list[tuple[int, int]]:
        self._compute()
        sx, sy = self.s_start
        if not math.isfinite(self.g[sy, sx]) and not math.isfinite(self.rhs[sy, sx]):
            return []
        path = [self.s_start]
        cur = self.s_start
        seen = {cur}
        while cur != self.s_goal:
            best, nxt = INF, None
            for s in self._succ(cur):
                c = self._cost(cur, s)
                v = c + self.g[s[1], s[0]]
                if v < best:
                    best, nxt = v, s
            if nxt is None or not math.isfinite(best) or nxt in seen:
                return []
            path.append(nxt)
            seen.add(nxt)
            cur = nxt
        return path
