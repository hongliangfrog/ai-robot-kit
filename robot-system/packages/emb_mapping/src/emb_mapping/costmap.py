"""分层代价地图（产业级清单 1.3，Nav2 costmap_2d 的结构）。

层按顺序合成（每层可以"取最大"或"覆盖"），最后一层为膨胀：
- `StaticLayer`：静态地图（占据 = LETHAL）；
- `ObstacleLayer`：激光 / 深度实时障碍（光线追踪清除 + 端点标记，带衰减）；
- `KeepoutLayer`：禁行区（LETHAL）/ 慢行区（中等代价，仅影响路径偏好）；
- `SocialLayer`：人的位置 → 高斯代价（按人的朝向 / 速度拉长，前方更大），让路径绕开人而不是贴着人走；
- `InflationLayer`：到最近 LETHAL 的距离 d → 代价 = 253 · exp(−k(d − r_inscribed))，r_inscribed 内为 INSCRIBED。

代价值：0 自由 · 1 ~ 252 越大越不想走 · 253 INSCRIBED（机器人中心在这里一定碰）· 254 LETHAL · 255 未知。
`GridPlanner` 接收 `master > threshold` 作为占据；A* 的代价项可直接用 `master`（`cost_for_planner`）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_mapping.occupancy import OccupancyGrid

FREE, INSCRIBED, LETHAL, UNKNOWN = 0, 253, 254, 255


class Layer:
    name = "layer"

    def update(self, master: np.ndarray, grid: OccupancyGrid) -> None:  # pragma: no cover - 接口
        raise NotImplementedError


@dataclass
class StaticLayer(Layer):
    static: OccupancyGrid
    unknown_as_lethal: bool = False
    name: str = "static"

    def update(self, master: np.ndarray, grid: OccupancyGrid) -> None:
        occ = self.static.grid > 0
        master[occ] = LETHAL


@dataclass
class ObstacleLayer(Layer):
    max_range_m: float = 4.0
    decay_s: float = 5.0
    name: str = "obstacle"
    marks: np.ndarray | None = None  # 最后一次被标记的时间
    now: float = 0.0

    def add_scan(
        self,
        grid: OccupancyGrid,
        pose_xyyaw: Sequence[float],
        angles: np.ndarray,
        ranges: np.ndarray,
        now: float,
    ) -> None:
        if self.marks is None or self.marks.shape != grid.grid.shape:
            self.marks = np.full(grid.grid.shape, -np.inf)
        self.now = float(now)
        x0, y0, yaw = (float(v) for v in pose_xyyaw)
        res = grid.resolution_m
        for a, r in zip(np.asarray(angles, float), np.asarray(ranges, float)):
            hit = math.isfinite(r) and r < self.max_range_m
            L = min(r if math.isfinite(r) else self.max_range_m, self.max_range_m)
            c, s = math.cos(yaw + a), math.sin(yaw + a)
            for k in range(int(L / res)):  # 光线追踪清除
                ix, iy = grid.world_to_cell(x0 + c * k * res, y0 + s * k * res)
                if not grid.in_bounds(ix, iy):
                    break
                self.marks[iy, ix] = -np.inf
            if hit:
                ix, iy = grid.world_to_cell(x0 + c * L, y0 + s * L)
                if grid.in_bounds(ix, iy):
                    self.marks[iy, ix] = now

    def update(self, master: np.ndarray, grid: OccupancyGrid) -> None:
        if self.marks is None:
            return
        live = (self.now - self.marks) <= self.decay_s
        master[live] = LETHAL


@dataclass
class KeepoutLayer(Layer):
    zones: object = None  # emb_mapping.zones.ZoneSet
    slow_cost: int = 120
    name: str = "keepout"

    def update(self, master: np.ndarray, grid: OccupancyGrid) -> None:
        if self.zones is None:
            return
        master[self.zones.rasterize(grid, "keepout")] = LETHAL  # type: ignore[attr-defined]
        slow = self.zones.rasterize(grid, "slow")  # type: ignore[attr-defined]
        master[slow] = np.maximum(master[slow], self.slow_cost)


@dataclass
class SocialLayer(Layer):
    people: list[tuple[float, float, float, float]] = field(default_factory=list)  # (x, y, vx, vy)
    amplitude: int = 200
    sigma_m: float = 0.45
    front_gain: float = 1.2  # 速度 1 m/s 时前方 σ 放大倍数
    name: str = "social"

    def update(self, master: np.ndarray, grid: OccupancyGrid) -> None:
        if not self.people:
            return
        h, w = master.shape
        xs = grid.origin_xy_m[0] + (np.arange(w) + 0.5) * grid.resolution_m
        ys = grid.origin_xy_m[1] + (np.arange(h) + 0.5) * grid.resolution_m
        X, Y = np.meshgrid(xs, ys)
        cost = np.zeros_like(X)
        for px, py, vx, vy in self.people:
            dx, dy = X - px, Y - py
            sp = math.hypot(vx, vy)
            if sp > 0.05:
                ux, uy = vx / sp, vy / sp
                along = dx * ux + dy * uy
                perp = -dx * uy + dy * ux
                sa = np.where(along > 0, self.sigma_m * (1 + self.front_gain * sp), self.sigma_m)
                g = np.exp(-(along**2) / (2 * sa**2) - perp**2 / (2 * self.sigma_m**2))
            else:
                g = np.exp(-(dx**2 + dy**2) / (2 * self.sigma_m**2))
            cost = np.maximum(cost, g)
        c = (cost * self.amplitude).astype(np.int32)
        np.maximum(master, np.minimum(c, INSCRIBED - 1), out=master, where=master < LETHAL)


@dataclass
class InflationLayer(Layer):
    inscribed_m: float = 0.27
    inflation_m: float = 0.6
    decay: float = 5.0
    name: str = "inflation"

    def update(self, master: np.ndarray, grid: OccupancyGrid) -> None:
        lethal = OccupancyGrid(
            (master >= LETHAL).astype(np.uint8), grid.resolution_m, grid.origin_xy_m
        )
        d = lethal.distance_field_m()
        infl = np.where(
            d <= self.inscribed_m,
            INSCRIBED,
            np.where(
                d <= self.inflation_m, INSCRIBED * np.exp(-self.decay * (d - self.inscribed_m)), 0
            ),
        )
        infl = infl.astype(np.int32)
        np.maximum(master, infl, out=master, where=master < LETHAL)


@dataclass
class LayeredCostmap:
    grid: OccupancyGrid  # 几何（分辨率、原点、尺寸）
    layers: list[Layer] = field(default_factory=list)
    master: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.master = np.zeros(self.grid.grid.shape, np.int32)

    def update(self) -> np.ndarray:
        self.master[:] = FREE
        for layer in self.layers:
            layer.update(self.master, self.grid)
        return self.master

    def cost(self, x: float, y: float) -> int:
        ix, iy = self.grid.world_to_cell(x, y)
        return int(self.master[iy, ix]) if self.grid.in_bounds(ix, iy) else UNKNOWN

    def as_occupancy(self, threshold: int = INSCRIBED) -> OccupancyGrid:
        """给 `GridPlanner`：代价 ≥ threshold 视为占据。"""
        return OccupancyGrid(
            (self.master >= threshold).astype(np.uint8),
            self.grid.resolution_m,
            self.grid.origin_xy_m,
        )

    def path_cost(self, xy: Sequence[tuple[float, float]]) -> float:
        return float(sum(self.cost(x, y) for x, y in xy))
