"""拓扑路网（控制导航待办 P3，Nav2 Route Server / 仓储 AMR 的固定路线）。

    rg = RouteGraph.load("configs/nav/route.yaml")
    route = rg.route((x0, y0), (x1, y1))      # RouteResult(nodes, edges, waypoints, speed_limits, length)

配置（YAML / JSON 同构）：

    nodes: [{id: a, x: 0, y: 0}, ...]
    edges: [{from: a, to: b, bidirectional: true, speed_limit: 0.3, cost_mult: 1.0}]

- 有向边（单行道）/ 双向边；边代价 = 长度 × `cost_mult`；`speed_limit` 随路点输出（导航器按段限速）；
- 临时封闭：`close(a, b)` / `open(a, b)`（施工、门关着），封闭边不参与路由；
- 首末段：起点 / 终点接到最近的"可直达"节点（`reachable(p, node)` 回调，通常是栅格规划器的
  `segment_free`；未提供则取最近节点）；
- A*（欧氏启发式）。
"""

from __future__ import annotations

import heapq
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from emb_core.errors import ConfigError, PlanningError


@dataclass(frozen=True)
class RouteEdge:
    a: str
    b: str
    length: float
    speed_limit: float | None = None
    cost_mult: float = 1.0


@dataclass
class RouteResult:
    nodes: list[str]
    waypoints: list[tuple[float, float]]
    speed_limits: list[float | None]  # 每段（waypoints[i] → waypoints[i+1]）的限速
    length: float


@dataclass
class RouteGraph:
    nodes: dict[str, tuple[float, float]] = field(default_factory=dict)
    adj: dict[str, dict[str, RouteEdge]] = field(default_factory=dict)
    closed: set[tuple[str, str]] = field(default_factory=set)

    # ---------------------------------------------------------------- 构建

    def add_node(self, nid: str, x: float, y: float) -> None:
        if not nid:
            raise ConfigError("路网节点 id 不能为空")
        self.nodes[nid] = (float(x), float(y))
        self.adj.setdefault(nid, {})

    def add_edge(
        self,
        a: str,
        b: str,
        bidirectional: bool = True,
        speed_limit: float | None = None,
        cost_mult: float = 1.0,
    ) -> None:
        if a not in self.nodes or b not in self.nodes:
            raise ConfigError(f"路网边 {a}→{b} 引用了不存在的节点")
        if cost_mult <= 0:
            raise ConfigError("cost_mult 必须为正")
        L = math.dist(self.nodes[a], self.nodes[b])
        self.adj[a][b] = RouteEdge(a, b, L, speed_limit, cost_mult)
        if bidirectional:
            self.adj[b][a] = RouteEdge(b, a, L, speed_limit, cost_mult)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> RouteGraph:
        g = RouteGraph()
        for n in d.get("nodes", []):
            g.add_node(str(n["id"]), float(n["x"]), float(n["y"]))
        for e in d.get("edges", []):
            sl = e.get("speed_limit")
            g.add_edge(
                str(e["from"]),
                str(e["to"]),
                bool(e.get("bidirectional", True)),
                float(sl) if sl is not None else None,
                float(e.get("cost_mult", 1.0)),
            )
        return g

    @staticmethod
    def load(path: str | Path) -> RouteGraph:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix in (".yaml", ".yml"):
            import yaml

            d = yaml.safe_load(text) or {}
        else:
            d = json.loads(text)
        return RouteGraph.from_dict(d)

    def close(self, a: str, b: str, both: bool = True) -> None:
        self.closed.add((a, b))
        if both:
            self.closed.add((b, a))

    def open(self, a: str, b: str, both: bool = True) -> None:
        self.closed.discard((a, b))
        if both:
            self.closed.discard((b, a))

    # ---------------------------------------------------------------- 查询

    def nearest(
        self,
        p: Sequence[float],
        reachable: Callable[[Sequence[float], Sequence[float]], bool] | None = None,
        k: int = 5,
    ) -> str | None:
        cands = sorted(self.nodes, key=lambda n: math.dist(self.nodes[n], (p[0], p[1])))
        for n in cands[:k]:
            if reachable is None or reachable(p, self.nodes[n]):
                return n
        return None

    def shortest(self, a: str, b: str) -> list[str]:
        if a not in self.nodes or b not in self.nodes:
            raise PlanningError("路网中没有该节点")
        gb = self.nodes[b]
        dist = {a: 0.0}
        parent: dict[str, str] = {}
        pq = [(math.dist(self.nodes[a], gb), 0.0, a)]
        done: set[str] = set()
        while pq:
            _, d, u = heapq.heappop(pq)
            if u in done:
                continue
            done.add(u)
            if u == b:
                path = [b]
                while path[-1] != a:
                    path.append(parent[path[-1]])
                return path[::-1]
            for v, e in self.adj.get(u, {}).items():
                if (u, v) in self.closed:
                    continue
                nd = d + e.length * e.cost_mult
                if nd < dist.get(v, math.inf):
                    dist[v], parent[v] = nd, u
                    heapq.heappush(pq, (nd + math.dist(self.nodes[v], gb), nd, v))
        raise PlanningError(f"路网中 {a} 到 {b} 不连通（可能有边被临时封闭）")

    def route(
        self,
        start: Sequence[float],
        goal: Sequence[float],
        reachable: Callable[[Sequence[float], Sequence[float]], bool] | None = None,
    ) -> RouteResult:
        a = self.nearest(start, reachable)
        b = self.nearest(goal, reachable)
        if a is None or b is None:
            raise PlanningError("起点或终点附近没有可直达的路网节点")
        ids = self.shortest(a, b)
        wps = (
            [(float(start[0]), float(start[1]))]
            + [self.nodes[n] for n in ids]
            + [(float(goal[0]), float(goal[1]))]
        )
        limits: list[float | None] = [None]
        for u, v in zip(ids, ids[1:]):
            limits.append(self.adj[u][v].speed_limit)
        limits.append(None)
        # 去掉与节点重合的起终点
        out_w, out_l = [wps[0]], []
        for w, lim in zip(wps[1:], limits):
            if math.dist(w, out_w[-1]) > 1e-6:
                out_w.append(w)
                out_l.append(lim)
        length = sum(math.dist(p, q) for p, q in zip(out_w, out_w[1:]))
        return RouteResult(ids, out_w, out_l, length)

    def speed_limit_at(self, route: RouteResult, p: Sequence[float]) -> float | None:
        """点 p 所在路段的限速（最近线段）。"""
        best, lim = math.inf, None
        for (a, b), sl in zip(zip(route.waypoints, route.waypoints[1:]), route.speed_limits):
            ax, ay = a
            dx, dy = b[0] - ax, b[1] - ay
            L2 = dx * dx + dy * dy
            t = (
                0.0
                if L2 < 1e-12
                else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
            )
            d = math.hypot(ax + t * dx - p[0], ay + t * dy - p[1])
            if d < best:
                best, lim = d, sl
        return lim


class RoutePlanner:
    """路网规划器：与 `GridPlanner.plan` 同接口；路网失败时回退栅格规划。

    不替换导航器的 `planner`（临时障碍层、区域规则都作用在栅格规划器上），而是作为
    `Navigator.global_planner` 钩子使用。"""

    def __init__(self, graph: RouteGraph, grid_planner: Any) -> None:
        self.graph = graph
        self.grid = grid_planner
        self.last: RouteResult | None = None

    def plan(self, start_xy: Sequence[float], goal_xy: Sequence[float]) -> Any:
        from emb_mapping.planning import PlannedPath

        try:
            r = self.graph.route(start_xy, goal_xy, self.grid.segment_free)
            ok = all(self.grid.segment_free(p, q) for p, q in zip(r.waypoints, r.waypoints[1:]))
            if not ok:
                raise PlanningError("路网路段被障碍挡住")
            self.last = r
            return PlannedPath(tuple(r.waypoints), len(r.waypoints), r.length, 0)
        except PlanningError:
            self.last = None
            return self.grid.plan(start_xy, goal_xy)
