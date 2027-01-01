"""区域规则（产品待办 P3）：禁行区、慢行区、隐私区。

家用产品必备："不要进婴儿房""厨房灶台附近慢一点""卧室不要拍照"。用户在控制台地图上画矩形 / 多边形：

- `keepout`：禁行区。叠加到规划器的静态地图（当作占据），导航永远不会规划进去；
  如果机器人已经在里面（被人推进去），允许沿最短路离开；
- `slow`：慢行区。机器人在区内时底盘速度倍率 `speed_scale`（默认 0.4）；
- `privacy`：隐私区。机器人在区内时**不保存图像**（飞行记录、诊断包、示教录制都跳过图像），
  感知只在内存里用，不落盘。

纯几何（多边形点包含 + 栅格光栅化），持久化 JSON；与地图坐标系一致。
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

KINDS = ("keepout", "slow", "privacy")


def point_in_polygon(x: float, y: float, poly: Sequence[Sequence[float]]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                inside = not inside
    return inside


@dataclass
class Zone:
    id: str
    kind: str
    polygon: list[tuple[float, float]]
    name: str = ""
    speed_scale: float = 0.4
    enabled: bool = True

    def validate(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"区域类型应为 {KINDS}")
        if len(self.polygon) < 3:
            raise ValueError("区域至少 3 个顶点")
        if not 0 < self.speed_scale <= 1:
            raise ValueError("speed_scale 应在 (0, 1]")

    def contains(self, x: float, y: float) -> bool:
        return self.enabled and point_in_polygon(x, y, self.polygon)


@dataclass
class ZoneSet:
    zones: dict[str, Zone] = field(default_factory=dict)
    path: Path | None = None

    @staticmethod
    def load(path: str | Path) -> ZoneSet:
        p = Path(path)
        zs = ZoneSet(path=p)
        if p.is_file():
            for d in json.loads(p.read_text(encoding="utf-8")).get("zones", []):
                z = Zone(
                    str(d["id"]),
                    str(d["kind"]),
                    [(float(a), float(b)) for a, b in d["polygon"]],
                    str(d.get("name", "")),
                    float(d.get("speed_scale", 0.4)),
                    bool(d.get("enabled", True)),
                )
                z.validate()
                zs.zones[z.id] = z
        return zs

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"zones": [asdict(z) for z in self.zones.values()]}, ensure_ascii=False, indent=1
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    def add(self, z: Zone) -> Zone:
        z.validate()
        self.zones[z.id] = z
        self.save()
        return z

    def remove(self, zid: str) -> bool:
        ok = self.zones.pop(zid, None) is not None
        if ok:
            self.save()
        return ok

    def at(self, x: float, y: float) -> list[Zone]:
        return [z for z in self.zones.values() if z.contains(x, y)]

    def speed_scale(self, x: float, y: float) -> float:
        return min((z.speed_scale for z in self.at(x, y) if z.kind == "slow"), default=1.0)

    def privacy(self, x: float, y: float) -> bool:
        return any(z.kind == "privacy" for z in self.at(x, y))

    def in_keepout(self, x: float, y: float) -> bool:
        return any(z.kind == "keepout" for z in self.at(x, y))

    def rasterize(self, grid: object, kind: str = "keepout") -> np.ndarray:
        """区域 → 与 `OccupancyGrid.grid` 同形状的布尔掩码。"""
        g = np.asarray(grid.grid)  # type: ignore[attr-defined]
        mask = np.zeros(g.shape, dtype=bool)
        polys = [z for z in self.zones.values() if z.enabled and z.kind == kind]
        if not polys:
            return mask
        h, w = g.shape
        for z in polys:
            xs = [p[0] for p in z.polygon]
            ys = [p[1] for p in z.polygon]
            ix0, iy0 = grid.world_to_cell(min(xs), min(ys))  # type: ignore[attr-defined]
            ix1, iy1 = grid.world_to_cell(max(xs), max(ys))  # type: ignore[attr-defined]
            for iy in range(max(0, iy0), min(h, iy1 + 1)):
                for ix in range(max(0, ix0), min(w, ix1 + 1)):
                    cx, cy = grid.cell_to_world(ix, iy)  # type: ignore[attr-defined]
                    if point_in_polygon(cx, cy, z.polygon):
                        mask[iy, ix] = True
        return mask

    def apply_keepout(self, grid: object, robot_xy: tuple[float, float] | None = None) -> object:
        """返回叠加了禁行区的地图副本；机器人当前所在格附近保持可通行（允许离开禁行区）。"""
        out = grid.copy()  # type: ignore[attr-defined]
        m = self.rasterize(grid, "keepout")
        out.grid[m] = 1
        if robot_xy is not None and self.in_keepout(*robot_xy):
            out.clear_disk(robot_xy[0], robot_xy[1], 0.4)
        return out
