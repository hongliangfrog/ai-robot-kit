"""台面自动发现（路线图 A2）：从 RGB-D 深度点云里找出"可以放东西的水平面"，生成场景图的支撑面草稿。

部署到新场所时，工程师不再手写 `world.surfaces`：机器人去每个地点看一眼，本模块给出候选台面
（范围、高度、面积、置信度），操作员只需要确认和命名。

方法（经典、确定性、真机可用；与 `RgbdObjectDetector` 共用法向估计）：
1. 深度反投影到世界系点云；
2. 法向近似竖直的像素是水平面候选；按高度直方图找峰（同一高度的水平面）；
3. 每个高度峰内按**水平位置**做栅格连通域（同一高度的两张桌子分开）；
4. 连通域的外接矩形（按 5% / 95% 百分位裁掉离群点）→ 台面范围；过滤掉地面、太小的面、太高的面；
5. 多次观测（不同地点 / 角度）合并：高度接近且范围重叠的合为一张台面，范围取并集。

输出 `SurfaceCandidate`，可直接转成 `SceneGraph` 的 `Surface`（`to_config`）。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.geometry import Transform
from emb_core.types import CameraFrame
from emb_mapping.rgbd_detector import RgbdObjectDetector


@dataclass(frozen=True)
class DiscoveryConfig:
    min_height_m: float = 0.25  # 低于此高度的水平面（地面、地毯）不算台面
    max_height_m: float = 1.40  # 高于此高度的（吊柜顶）手臂够不到
    min_area_m2: float = 0.04  # 至少 20 cm × 20 cm
    height_bin_m: float = 0.01
    min_plane_points: int = 150
    grid_m: float = 0.02  # 水平连通域栅格
    normal_min_z: float = 0.92
    max_range_m: float = 3.0
    merge_height_tol_m: float = 0.03  # 两次观测高度差在此内、范围重叠 → 同一台面
    # 输出范围向内收：法向估计已经丢掉了边缘一圈像素（台面边缘本身就会内缩 1 ~ 2 个像素的投影距离），
    # 这里只再收 1 cm，放置时 Surface.margin_m 另有余量
    shrink_m: float = 0.01


@dataclass
class SurfaceCandidate:
    bounds_xy_m: tuple[float, float, float, float]
    z_m: float
    points: int
    observations: int = 1
    sources: list[str] = field(default_factory=list)  # 在哪些地点被看到

    @property
    def area_m2(self) -> float:
        x0, y0, x1, y1 = self.bounds_xy_m
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)

    @property
    def center_xy(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bounds_xy_m
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    def overlaps(self, other: SurfaceCandidate, pad: float = 0.05) -> bool:
        a, b = self.bounds_xy_m, other.bounds_xy_m
        return not (
            a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1]
        )

    def to_config(
        self, place: str = "", names: Sequence[str] = (), room: str = ""
    ) -> dict[str, object]:
        return {
            "bounds_xy_m": [round(v, 3) for v in self.bounds_xy_m],
            "z_m": round(self.z_m, 3),
            "room": room,
            "place": place,
            "names": list(names),
        }


def _points_world(
    frame: CameraFrame, T: Transform, max_range_m: float
) -> tuple[np.ndarray, np.ndarray]:
    K = frame.intrinsics
    assert K is not None, "discover() 已检查过内参"
    depth = np.asarray(frame.depth_m, dtype=np.float64)
    h, w = depth.shape
    us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < max_range_m)
    z = np.where(valid, depth, 0.0)
    pc = np.stack([(us - K.cx) / K.fx * z, (vs - K.cy) / K.fy * z, z], axis=-1)
    pw = pc @ np.asarray(T.rotation).T + np.asarray(T.translation_m)
    return pw, valid


def _components(cells: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """8 邻域连通域（纯 Python，候选栅格数量小）。"""
    out: list[list[tuple[int, int]]] = []
    left = set(cells)
    while left:
        seed = left.pop()
        comp, stack = [seed], [seed]
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (cx + dx, cy + dy)
                    if n in left:
                        left.remove(n)
                        comp.append(n)
                        stack.append(n)
        out.append(comp)
    return out


def discover(
    frame: CameraFrame,
    T_world_cam: Transform,
    config: DiscoveryConfig | None = None,
    source: str = "",
) -> list[SurfaceCandidate]:
    """单帧 RGB-D → 台面候选。"""
    c = config or DiscoveryConfig()
    if frame.depth_m is None or frame.intrinsics is None:
        return []
    pw, valid = _points_world(frame, T_world_cam, c.max_range_m)
    horiz = RgbdObjectDetector.normals_z(pw, valid) > c.normal_min_z
    pts = pw[horiz]
    pts = pts[(pts[:, 2] >= c.min_height_m) & (pts[:, 2] <= c.max_height_m)]
    if pts.shape[0] < c.min_plane_points:
        return []
    zs = pts[:, 2]
    bins = np.arange(float(zs.min()), float(zs.max()) + 2 * c.height_bin_m, c.height_bin_m)
    hist, edges = np.histogram(zs, bins=bins)
    out: list[SurfaceCandidate] = []
    used = np.zeros(hist.size, dtype=bool)
    for i in np.argsort(-hist):
        if hist[i] < c.min_plane_points or used[i]:
            continue
        lo, hi = max(0, i - 1), min(hist.size, i + 2)  # 峰 ± 1 格
        used[lo:hi] = True
        sel = pts[(zs >= edges[lo]) & (zs < edges[hi])]
        z = float(np.median(sel[:, 2]))
        cells: dict[tuple[int, int], int] = {}
        for x, y in zip(
            np.floor(sel[:, 0] / c.grid_m).astype(int),
            np.floor(sel[:, 1] / c.grid_m).astype(int),
            strict=True,
        ):
            cells[(int(x), int(y))] = cells.get((int(x), int(y)), 0) + 1
        dense = {k for k, n in cells.items() if n >= 2}
        for comp in _components(dense):
            if len(comp) * c.grid_m * c.grid_m < c.min_area_m2:
                continue
            # 范围用该连通域内**点**的 1% / 99% 百分位（按点数加权，比按栅格更贴边；离群点仍被裁掉）
            keys = set(comp)
            ix = np.floor(sel[:, 0] / c.grid_m).astype(int)
            iy = np.floor(sel[:, 1] / c.grid_m).astype(int)
            inside = np.fromiter(
                ((int(a), int(b)) in keys for a, b in zip(ix, iy, strict=True)), bool, ix.size
            )
            px, py = sel[inside, 0], sel[inside, 1]
            x0, x1 = float(np.percentile(px, 1)), float(np.percentile(px, 99))
            y0, y1 = float(np.percentile(py, 1)), float(np.percentile(py, 99))
            s = c.shrink_m
            b = (x0 + s, y0 + s, x1 - s, y1 - s)
            if b[2] <= b[0] or b[3] <= b[1]:
                continue
            npts = sum(cells[k] for k in comp)
            out.append(SurfaceCandidate(b, z, npts, 1, [source] if source else []))
    return out


def merge(
    cands: Iterable[SurfaceCandidate], config: DiscoveryConfig | None = None
) -> list[SurfaceCandidate]:
    """合并多次观测：高度接近且范围重叠 → 同一台面（范围取并集，高度按点数加权）。"""
    c = config or DiscoveryConfig()
    merged: list[SurfaceCandidate] = []
    for cand in sorted(cands, key=lambda s: -s.points):
        hit = next(
            (
                m
                for m in merged
                if abs(m.z_m - cand.z_m) <= c.merge_height_tol_m and m.overlaps(cand)
            ),
            None,
        )
        if hit is None:
            merged.append(
                SurfaceCandidate(
                    cand.bounds_xy_m, cand.z_m, cand.points, cand.observations, list(cand.sources)
                )
            )
            continue
        a, b = hit.bounds_xy_m, cand.bounds_xy_m
        n = hit.points + cand.points
        hit.z_m = (hit.z_m * hit.points + cand.z_m * cand.points) / n
        hit.bounds_xy_m = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        hit.points = n
        hit.observations += cand.observations
        hit.sources += [s for s in cand.sources if s not in hit.sources]
    return [m for m in merged if m.area_m2 >= c.min_area_m2]


def nearest_place(cand: SurfaceCandidate, places: dict[str, tuple[float, float]]) -> str:
    """离台面中心最近的命名地点（作为操作点草稿；操作员可改）。"""
    cx, cy = cand.center_xy
    return (
        min(places, key=lambda k: math.hypot(places[k][0] - cx, places[k][1] - cy))
        if places
        else ""
    )


def compare(
    found: Sequence[SurfaceCandidate],
    registered: dict[str, tuple[tuple[float, float, float, float], float]],
) -> list[dict[str, object]]:
    """自动发现 vs 已登记：每张已登记台面找高度最接近且重叠的候选，报告范围误差（验收用）。"""
    rows = []
    for sid, (bounds, z) in registered.items():
        reg = SurfaceCandidate(bounds, z, 0)
        best = min(
            (f for f in found if f.overlaps(reg, pad=0.0)),
            key=lambda f: abs(f.z_m - z),
            default=None,
        )
        if best is None:
            rows.append({"surface": sid, "found": False})
            continue
        err = max(abs(a - b) for a, b in zip(best.bounds_xy_m, bounds, strict=True))
        rows.append(
            {
                "surface": sid,
                "found": True,
                "z_error_m": round(abs(best.z_m - z), 3),
                "max_edge_error_m": round(err, 3),
            }
        )
    return rows
