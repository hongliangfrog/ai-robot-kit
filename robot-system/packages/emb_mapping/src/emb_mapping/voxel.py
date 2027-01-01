"""稀疏 3D 体素占据地图（产业级清单 1.3，OctoMap 的哈希版本）。

- 体素键 = floor(p / res)；值为 log-odds（命中 +l_hit、穿过 −l_miss、限幅）；
- `insert(points, origin)`：深度点云插入（光线穿过的体素减、端点体素加；光线步进按体素）；
- `occupied(threshold)`：占据体素中心；
- `height_map(z_min, z_max)`：投影成 2D——每个 (x, y) 格在 [z_min, z_max] 内是否有占据（桌子下面能过、桌面挡手臂）；
- `to_costmap_grid(...)`：给导航的 `OccupancyGrid`（只看机器人高度范围内的障碍，比 2D 激光多看到桌腿以上的桌面、悬空物）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_mapping.occupancy import OccupancyGrid


@dataclass
class VoxelMap:
    resolution_m: float = 0.05
    l_hit: float = 0.85
    l_miss: float = -0.4
    l_min: float = -2.0
    l_max: float = 3.5
    max_range_m: float = 4.0
    cells: dict[tuple[int, int, int], float] = field(default_factory=dict)

    def key(self, p: np.ndarray) -> tuple[int, int, int]:
        k = np.floor(np.asarray(p, float) / self.resolution_m).astype(np.int64)
        return int(k[0]), int(k[1]), int(k[2])

    def _add(self, k: tuple[int, int, int], d: float) -> None:
        self.cells[k] = min(self.l_max, max(self.l_min, self.cells.get(k, 0.0) + d))

    def insert(self, points: np.ndarray, origin: Sequence[float], clear: bool = True) -> None:
        o = np.asarray(origin, float)
        hit_keys: set[tuple[int, int, int]] = set()
        free_keys: set[tuple[int, int, int]] = set()
        for p in np.asarray(points, float):
            v = p - o
            L = float(np.linalg.norm(v))
            if L < 1e-6:
                continue
            if self.max_range_m < L:
                p = o + v / L * self.max_range_m
                L = self.max_range_m
                hit = False
            else:
                hit = True
            if clear:
                n = int(L / self.resolution_m)
                for t in np.linspace(0, 1, max(n, 1), endpoint=False)[1:]:
                    free_keys.add(self.key(o + v / np.linalg.norm(v) * L * t))
            if hit:
                hit_keys.add(self.key(p))
        for k in free_keys - hit_keys:
            self._add(k, self.l_miss)
        for k in hit_keys:
            self._add(k, self.l_hit)

    def occupied(self, threshold: float = 0.0) -> np.ndarray:
        ks = [k for k, v in self.cells.items() if v > threshold]
        if not ks:
            return np.zeros((0, 3))
        return (np.asarray(ks, float) + 0.5) * self.resolution_m

    def height_map(
        self, z_min: float, z_max: float, threshold: float = 0.0
    ) -> dict[tuple[int, int], float]:
        """(ix, iy) → 该列在高度范围内最高的占据体素高度。"""
        out: dict[tuple[int, int], float] = {}
        for (ix, iy, iz), v in self.cells.items():
            z = (iz + 0.5) * self.resolution_m
            if v > threshold and z_min <= z <= z_max:
                out[(ix, iy)] = max(out.get((ix, iy), -np.inf), z)
        return out

    def to_occupancy(
        self,
        bounds_xy_m: Sequence[float],
        z_min: float = 0.05,
        z_max: float = 1.4,
        threshold: float = 0.0,
    ) -> OccupancyGrid:
        g = OccupancyGrid.empty(bounds_xy_m, self.resolution_m)
        for (ix, iy), _z in self.height_map(z_min, z_max, threshold).items():
            x, y = (ix + 0.5) * self.resolution_m, (iy + 0.5) * self.resolution_m
            cx, cy = g.world_to_cell(x, y)
            if g.in_bounds(cx, cy):
                g.grid[cy, cx] = 1
        return g
