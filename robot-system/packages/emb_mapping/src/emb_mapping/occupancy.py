"""二维占据栅格地图（导航用，ADR-0020）。

坐标约定：地图坐标系与世界 / 地图 frame 一致（米），栅格 `grid[iy, ix]`，原点 `origin_xy_m` 是
栅格 (0, 0) 的左下角；值 0 = 空闲，1 = 占据（未知按占据处理，保守）。

来源：
- `from_boxes`：由障碍物的平面包围盒生成（仿真中来自场景 JSON / MJCF，真机上来自 SLAM 建图后导出的地图）；
- `from_pgm`：读取 ROS map_server 格式（PGM + YAML），与 Nav2 / RTAB-Map 导出的地图兼容；
- `mark_scan`：用激光扫描实时标记新障碍（局部避障）。

`inflate(radius_m)` 按机器人半径膨胀障碍，规划时把机器人当成点处理。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.types import FloatArray


@dataclass(frozen=True)
class Box2D:
    """平面有向包围盒：中心、半尺寸、偏航角。"""

    cx_m: float
    cy_m: float
    hx_m: float
    hy_m: float
    yaw_rad: float = 0.0


class OccupancyGrid:
    """占据栅格。`grid` 为 (H, W) uint8。"""

    def __init__(self, grid: np.ndarray, resolution_m: float, origin_xy_m: Sequence[float]) -> None:
        g = np.asarray(grid, dtype=np.uint8)
        if g.ndim != 2 or g.size == 0:
            raise ValidationError(f"栅格应为非空二维数组，实际 {g.shape}")
        if resolution_m <= 0:
            raise ValidationError("resolution_m 必须为正")
        self.grid = (g > 0).astype(np.uint8)
        self.resolution_m = float(resolution_m)
        self.origin_xy_m = (float(origin_xy_m[0]), float(origin_xy_m[1]))

    # ---------------------------------------------------------------- 构造

    @staticmethod
    def empty(bounds_xy_m: Sequence[float], resolution_m: float) -> OccupancyGrid:
        """`bounds_xy_m = [xmin, ymin, xmax, ymax]`，全部空闲。"""
        x0, y0, x1, y1 = (float(v) for v in bounds_xy_m)
        if x1 <= x0 or y1 <= y0:
            raise ValidationError(f"地图范围非法：{bounds_xy_m}")
        w = int(math.ceil((x1 - x0) / resolution_m))
        h = int(math.ceil((y1 - y0) / resolution_m))
        return OccupancyGrid(np.zeros((h, w), dtype=np.uint8), resolution_m, (x0, y0))

    @staticmethod
    def from_boxes(
        boxes: Iterable[Box2D], bounds_xy_m: Sequence[float], resolution_m: float = 0.05
    ) -> OccupancyGrid:
        occ = OccupancyGrid.empty(bounds_xy_m, resolution_m)
        for b in boxes:
            occ.fill_box(b)
        return occ

    @staticmethod
    def from_pgm(yaml_path: str | Path) -> OccupancyGrid:
        """ROS map_server 格式：YAML（image、resolution、origin、occupied_thresh、negate）+ PGM(P5)。"""
        import yaml

        p = Path(yaml_path)
        meta = yaml.safe_load(p.read_text(encoding="utf-8"))
        try:
            img_path = p.parent / str(meta["image"])
            res = float(meta["resolution"])
            origin = [float(v) for v in meta["origin"][:2]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"地图 YAML 缺少 image / resolution / origin：{exc}") from exc
        occ_th = float(meta.get("occupied_thresh", 0.65))
        negate = int(meta.get("negate", 0))
        img = _read_pgm(img_path).astype(np.float64) / 255.0
        p_occ = img if negate else 1.0 - img
        # PGM 第一行是地图最上方（y 最大）；栅格第 0 行是 y 最小
        grid = (p_occ[::-1] >= occ_th).astype(np.uint8)
        # 未知（通常是 205 灰）按占据
        unknown = np.abs(img[::-1] - 205.0 / 255.0) < 1e-3
        grid[unknown] = 1
        return OccupancyGrid(grid, res, origin)

    def save_pgm(self, yaml_path: str | Path) -> None:
        """保存为 ROS map_server 格式（与 `from_pgm` 往返一致）。"""
        p = Path(yaml_path)
        img_path = p.with_suffix(".pgm")
        img = np.where(self.grid[::-1] > 0, 0, 254).astype(np.uint8)
        h, w = img.shape
        img_path.write_bytes(f"P5\n{w} {h}\n255\n".encode("ascii") + img.tobytes())
        p.write_text(
            f"image: {img_path.name}\nresolution: {self.resolution_m}\n"
            f"origin: [{self.origin_xy_m[0]}, {self.origin_xy_m[1]}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n",
            encoding="utf-8",
        )

    # ---------------------------------------------------------------- 坐标

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.grid.shape[0]), int(self.grid.shape[1])

    def world_to_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        """返回 (ix, iy)；可能在地图外。"""
        return (
            int(math.floor((x_m - self.origin_xy_m[0]) / self.resolution_m)),
            int(math.floor((y_m - self.origin_xy_m[1]) / self.resolution_m)),
        )

    def cell_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        """栅格中心的世界坐标。"""
        return (
            self.origin_xy_m[0] + (ix + 0.5) * self.resolution_m,
            self.origin_xy_m[1] + (iy + 0.5) * self.resolution_m,
        )

    def in_bounds(self, ix: int, iy: int) -> bool:
        h, w = self.shape
        return 0 <= ix < w and 0 <= iy < h

    def is_free(self, x_m: float, y_m: float) -> bool:
        ix, iy = self.world_to_cell(x_m, y_m)
        return self.in_bounds(ix, iy) and self.grid[iy, ix] == 0

    # ---------------------------------------------------------------- 编辑

    def fill_box(self, b: Box2D, value: int = 1) -> None:
        c, s = math.cos(b.yaw_rad), math.sin(b.yaw_rad)
        ex = abs(c) * b.hx_m + abs(s) * b.hy_m
        ey = abs(s) * b.hx_m + abs(c) * b.hy_m
        ix0, iy0 = self.world_to_cell(b.cx_m - ex, b.cy_m - ey)
        ix1, iy1 = self.world_to_cell(b.cx_m + ex, b.cy_m + ey)
        h, w = self.shape
        ix0, iy0 = max(ix0, 0), max(iy0, 0)
        ix1, iy1 = min(ix1, w - 1), min(iy1, h - 1)
        if ix0 > ix1 or iy0 > iy1:
            return
        xs = self.origin_xy_m[0] + (np.arange(ix0, ix1 + 1) + 0.5) * self.resolution_m
        ys = self.origin_xy_m[1] + (np.arange(iy0, iy1 + 1) + 0.5) * self.resolution_m
        X, Y = np.meshgrid(xs - b.cx_m, ys - b.cy_m)
        # 旋转到盒子坐标系；栅格中心离盒子边不超过半个栅格即算占据（小物体不漏）
        lx, ly = c * X + s * Y, -s * X + c * Y
        pad = 0.5 * self.resolution_m
        inside = (np.abs(lx) <= b.hx_m + pad) & (np.abs(ly) <= b.hy_m + pad)
        region = self.grid[iy0 : iy1 + 1, ix0 : ix1 + 1]
        region[inside] = 1 if value else 0

    def clear_disk(self, x_m: float, y_m: float, radius_m: float) -> None:
        """清出一片空闲区（例如机器人当前位置被误标为障碍时）。"""
        self._disk(x_m, y_m, radius_m, 0)

    def _disk(self, x_m: float, y_m: float, radius_m: float, value: int) -> None:
        r = int(math.ceil(radius_m / self.resolution_m))
        cx, cy = self.world_to_cell(x_m, y_m)
        h, w = self.shape
        y0, y1 = max(cy - r, 0), min(cy + r, h - 1)
        x0, x1 = max(cx - r, 0), min(cx + r, w - 1)
        if x0 > x1 or y0 > y1:
            return
        Y, X = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        mask = (X - cx) ** 2 + (Y - cy) ** 2 <= r * r
        self.grid[y0 : y1 + 1, x0 : x1 + 1][mask] = value

    def mark_scan(
        self,
        pose_xy_yaw: Sequence[float],
        angles_rad: FloatArray,
        ranges_m: FloatArray,
        max_range_m: float,
    ) -> int:
        """把激光扫描的命中点标为占据（不做射线清除，保守），返回新增占据栅格数。"""
        x, y, yaw = (float(v) for v in pose_xy_yaw)
        a = np.asarray(angles_rad, dtype=np.float64) + yaw
        r = np.asarray(ranges_m, dtype=np.float64)
        hit = np.isfinite(r) & (r > 0) & (r < max_range_m)
        px = x + r[hit] * np.cos(a[hit])
        py = y + r[hit] * np.sin(a[hit])
        ix = np.floor((px - self.origin_xy_m[0]) / self.resolution_m).astype(np.int64)
        iy = np.floor((py - self.origin_xy_m[1]) / self.resolution_m).astype(np.int64)
        h, w = self.shape
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        before = int(self.grid.sum())
        self.grid[iy[ok], ix[ok]] = 1
        return int(self.grid.sum()) - before

    def inflate(self, radius_m: float) -> OccupancyGrid:
        """按圆形结构元膨胀障碍，返回新地图（半径四舍五入到栅格；`fill_box` 已留半格余量）。"""
        r = int(round(radius_m / self.resolution_m))
        if r <= 0:
            return self.copy()
        src = self.grid.astype(bool)
        out = src.copy()
        h, w = src.shape
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r or (dx == 0 and dy == 0):
                    continue
                ys = slice(max(0, dy), h + min(0, dy))
                yd = slice(max(0, -dy), h + min(0, -dy))
                xs = slice(max(0, dx), w + min(0, dx))
                xd = slice(max(0, -dx), w + min(0, -dx))
                out[yd, xd] |= src[ys, xs]
        return OccupancyGrid(out.astype(np.uint8), self.resolution_m, self.origin_xy_m)

    def distance_field_m(self) -> np.ndarray:
        """每个栅格到最近障碍的距离（米），两遍 8 邻域倒角距离近似。规划代价用。"""
        inf = 1e9
        d = np.where(self.grid > 0, 0.0, inf)
        h, w = d.shape
        s2 = math.sqrt(2.0)
        for iy in range(h):
            row = d[iy]
            if iy > 0:
                up = d[iy - 1]
                row[:] = np.minimum(row, up + 1.0)
                row[1:] = np.minimum(row[1:], up[:-1] + s2)
                row[:-1] = np.minimum(row[:-1], up[1:] + s2)
            for ix in range(1, w):
                row[ix] = min(row[ix], row[ix - 1] + 1.0)
        for iy in range(h - 1, -1, -1):
            row = d[iy]
            if iy < h - 1:
                dn = d[iy + 1]
                row[:] = np.minimum(row, dn + 1.0)
                row[1:] = np.minimum(row[1:], dn[:-1] + s2)
                row[:-1] = np.minimum(row[:-1], dn[1:] + s2)
            for ix in range(w - 2, -1, -1):
                row[ix] = min(row[ix], row[ix + 1] + 1.0)
        return d * self.resolution_m

    def copy(self) -> OccupancyGrid:
        return OccupancyGrid(self.grid.copy(), self.resolution_m, self.origin_xy_m)

    def to_ascii(self, path: Sequence[tuple[float, float]] = (), step: int = 2) -> str:
        """文本预览（调试用）：# 障碍，. 空闲，* 路径。北（y 大）在上。"""
        g = self.grid[::step, ::step].copy().astype(np.int8)
        for x, y in path:
            ix, iy = self.world_to_cell(x, y)
            if self.in_bounds(ix, iy):
                g[iy // step, ix // step] = 2
        chars = {0: ".", 1: "#", 2: "*"}
        return "\n".join("".join(chars[int(v)] for v in row) for row in g[::-1])


def _read_pgm(path: Path) -> np.ndarray:
    data = path.read_bytes()
    tokens: list[bytes] = []
    i = 0
    while len(tokens) < 4:
        while data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            while data[i : i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j : j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    if tokens[0] != b"P5":
        raise ConfigError(f"只支持二进制 PGM（P5）：{path}")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if maxval > 255:
        raise ConfigError("只支持 8 位 PGM")
    raw = np.frombuffer(data[i + 1 : i + 1 + w * h], dtype=np.uint8)
    if raw.size != w * h:
        raise ConfigError(f"PGM 数据长度不符：{path}")
    return raw.reshape(h, w)
