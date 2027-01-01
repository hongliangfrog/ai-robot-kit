"""长期建图（能力盘点 §不具备 5：家具挪动后要重新建图）。

做法（lifelong mapping 的简化版，参考 Nav2 / Cartographer 的"地图差异 + 持久性证据"思路）：

- 每次定位成功（匹配分数高）后，把激光扫描与静态地图对比：
  - **新障碍**：激光端点落在静态地图的空闲格 → `add` 证据 +1；
  - **消失的障碍**：激光光束穿过静态地图的占据格（光束长度 > 到该格距离）→ `remove` 证据 +1；
- 证据按格累计，**跨越足够长时间**（`min_span_s`，默认 10 分钟）且次数足够（`min_hits`）才算持久变化
  （行人、临时放的包不会进地图）；
- 同一格方向相反的证据互相抵消；长时间没有新证据的格衰减；
- `proposal()` 给出变更格清单 + 预览；操作员在控制台确认后 `apply()` 生成新地图并保存（旧版本保留，可回滚）。
  **不自动改地图**：地图变了会影响定位，必须人确认（或配置 `auto_apply` 且变化面积小于阈值）。

只在定位可信时累计（`accumulate(..., loc_score)`），避免定位偏了把整面墙"挪走"。
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from emb_mapping.occupancy import OccupancyGrid


@dataclass(frozen=True)
class MapUpdateConfig:
    min_loc_score: float = 0.6
    min_hits: int = 20
    min_span_s: float = 600.0
    decay_s: float = 3 * 24 * 3600.0
    max_range_m: float = 6.0
    auto_apply_max_cells: int = 0  # > 0：变化格数不超过它时自动应用（默认关闭）
    protect_radius_m: float = 0.0  # 充电桩等关键地点周围不自动修改（由 apply 的 protect 参数给出）


@dataclass
class _Cell:
    add: int = 0
    remove: int = 0
    first_s: float = 0.0
    last_s: float = 0.0


@dataclass
class MapChange:
    ix: int
    iy: int
    kind: str  # add / remove
    hits: int
    span_s: float


@dataclass
class MapUpdater:
    grid: OccupancyGrid
    config: MapUpdateConfig = field(default_factory=MapUpdateConfig)
    cells: dict[tuple[int, int], _Cell] = field(default_factory=dict)
    scans_used: int = 0

    def _bump(self, key: tuple[int, int], kind: str, now: float) -> None:
        c = self.cells.get(key)
        if c is None:
            c = self.cells[key] = _Cell(first_s=now, last_s=now)
        if now - c.last_s > self.config.decay_s:
            c.add = c.remove = 0
            c.first_s = now
        if kind == "add":
            c.add += 1
            c.remove = max(0, c.remove - 1)
        else:
            c.remove += 1
            c.add = max(0, c.add - 1)
        c.last_s = now

    def accumulate(
        self,
        pose_xyyaw: tuple[float, float, float],
        angles: np.ndarray,
        ranges: np.ndarray,
        loc_score: float,
        now_s: float | None = None,
    ) -> bool:
        """累计一帧证据。定位不可信时忽略并返回 False。"""
        if loc_score < self.config.min_loc_score:
            return False
        now = time.time() if now_s is None else float(now_s)
        g = self.grid
        x0, y0, yaw = (float(v) for v in pose_xyyaw)
        res = float(g.resolution_m)
        for a, r in zip(np.asarray(angles, float), np.asarray(ranges, float)):
            hit = math.isfinite(r) and r < self.config.max_range_m
            length = min(
                r if math.isfinite(r) else self.config.max_range_m, self.config.max_range_m
            )
            th = yaw + a
            ca, sa = math.cos(th), math.sin(th)
            # 光束穿过的格（不含端点前 1 格）：静态占据 → 消失证据
            n = int(length / res) - 1
            for k in range(1, max(n, 0)):
                ix, iy = g.world_to_cell(x0 + ca * k * res, y0 + sa * k * res)
                if not g.in_bounds(ix, iy):
                    break
                if g.grid[iy, ix]:
                    self._bump((ix, iy), "remove", now)
            if hit:
                ix, iy = g.world_to_cell(x0 + ca * length, y0 + sa * length)
                if g.in_bounds(ix, iy) and not g.grid[iy, ix]:
                    # 端点附近 1 格内有静态障碍 → 只是测距噪声，不算新障碍
                    y_lo, y_hi = max(0, iy - 1), min(g.grid.shape[0], iy + 2)
                    x_lo, x_hi = max(0, ix - 1), min(g.grid.shape[1], ix + 2)
                    if not g.grid[y_lo:y_hi, x_lo:x_hi].any():
                        self._bump((ix, iy), "add", now)
        self.scans_used += 1
        return True

    def proposal(self, now_s: float | None = None) -> list[MapChange]:
        now = time.time() if now_s is None else float(now_s)
        c = self.config
        out = []
        for (ix, iy), cell in self.cells.items():
            if now - cell.last_s > c.decay_s:
                continue
            span = cell.last_s - cell.first_s
            if span < c.min_span_s:
                continue
            if cell.add >= c.min_hits and cell.add > 2 * cell.remove:
                out.append(MapChange(ix, iy, "add", cell.add, span))
            elif cell.remove >= c.min_hits and cell.remove > 2 * cell.add:
                out.append(MapChange(ix, iy, "remove", cell.remove, span))
        return sorted(out, key=lambda m: (m.iy, m.ix))

    def apply(
        self,
        changes: Sequence[MapChange],
        protect_xy: Sequence[tuple[float, float]] = (),
        protect_radius_m: float = 0.5,
    ) -> OccupancyGrid:
        """生成新地图（不修改原地图对象）。`protect_xy` 周围（充电桩、地点）不做修改。"""
        g = self.grid.copy()
        for ch in changes:
            x, y = g.cell_to_world(ch.ix, ch.iy)
            if any(math.hypot(x - px, y - py) < protect_radius_m for px, py in protect_xy):
                continue
            g.grid[ch.iy, ch.ix] = 1 if ch.kind == "add" else 0
        for ch in changes:
            self.cells.pop((ch.ix, ch.iy), None)
        return g

    def maybe_auto_apply(self, now_s: float | None = None) -> OccupancyGrid | None:
        n = self.config.auto_apply_max_cells
        if n <= 0:
            return None
        ch = self.proposal(now_s)
        if not ch or len(ch) > n:
            return None
        return self.apply(ch)

    def preview(self, changes: Sequence[MapChange], step: int = 1) -> list[str]:
        """ASCII 预览：`#` 原占据、`.` 空闲、`+` 新增、`-` 删除（北在上）。"""
        g = self.grid.grid
        rows = [["#" if v else "." for v in row] for row in g]
        for ch in changes:
            rows[ch.iy][ch.ix] = "+" if ch.kind == "add" else "-"
        return ["".join(r[::step]) for r in rows[::-step]]


def save_versioned(grid: OccupancyGrid, yaml_path: str | Path) -> Path:
    """保存新地图；已存在的旧文件先改名为 `<名>.<时间戳>.yaml/.pgm`（回滚 = 改回文件名）。"""
    p = Path(yaml_path)
    if p.is_file():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for suffix in (".yaml", ".pgm"):
            old = p.with_suffix(suffix)
            if old.is_file():
                old.rename(p.with_name(f"{p.stem}.{stamp}{suffix}"))
    grid.save_pgm(p)
    return p
