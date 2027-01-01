"""碰撞监控（控制导航待办 C6，Nav2 collision_monitor）：独立于规划器，直接看传感器点与速度指令。

多边形区域（机体系），按顺序检查，取最严格的动作：
- `stop`：区域内点数 ≥ `min_points` → 零速；
- `slowdown`：区域内点数 ≥ `min_points` → 速度乘 `slowdown_ratio`；
- `limit`：区域内点数 ≥ `min_points` → 线速度 ≤ `linear_limit`、角速度 ≤ `angular_limit`（等比例缩放，方向不变）；

精化 R3：`source_timeout_s`（点云过期 → 停车，action = "stale"）；`release_s`（最后一次触发后保持，防边缘抖动）；
多边形外接框预筛选。
- `approach`：按当前指令前向仿真机器人外形多边形，求碰撞时间 t；t < `time_before_collision` 时
  速度缩放为 t / time_before_collision（离得越近越慢，给出平滑的"接近"行为）。

点源：激光 (angles, ranges) 转机体系点；也可直接给点（深度相机投影后的低障碍）。
`min_points` 去噪（单个噪点不触发）。所有区域都不触发 → 指令原样通过。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


def points_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """射线法（向量化）：pts (N, 2)、poly (M, 2) → bool (N,)。"""
    if len(pts) == 0:
        return np.zeros(0, bool)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def box(x_min: float, x_max: float, y_min: float, y_max: float) -> list[tuple[float, float]]:
    return [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]


@dataclass(frozen=True)
class Zone:
    name: str
    action: str  # stop | slowdown | limit | approach
    polygon: tuple[tuple[float, float], ...]  # 机体系；approach 时为机器人外形
    min_points: int = 3
    slowdown_ratio: float = 0.4
    time_before_collision: float = 1.2
    sim_dt: float = 0.1
    linear_limit: float = 0.2  # limit：线速度上限（m/s）
    angular_limit: float = 0.5  # limit：角速度上限（rad/s）
    release_s: float = 0.0  # 精化 R3：触发后至少保持这么久才解除（迟滞，防边缘抖动）

    def validate(self) -> None:
        if self.action not in ("stop", "slowdown", "limit", "approach"):
            raise ValueError(f"区域 {self.name}：未知动作 {self.action}")
        if len(self.polygon) < 3:
            raise ValueError(f"区域 {self.name}：多边形至少 3 个点")
        if not 0.0 <= self.slowdown_ratio <= 1.0:
            raise ValueError(f"区域 {self.name}：slowdown_ratio 应在 [0, 1]")
        if self.linear_limit < 0 or self.angular_limit < 0 or self.release_s < 0:
            raise ValueError(f"区域 {self.name}：限速与释放时间不能为负")

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return min(xs), max(xs), min(ys), max(ys)


@dataclass
class MonitorResult:
    cmd: tuple[float, float, float]
    action: str = ""  # 触发的动作（空 = 未触发；stale = 传感器数据过期）
    zone: str = ""
    scale: float = 1.0


@dataclass
class CollisionMonitor:
    zones: list[Zone] = field(default_factory=list)
    last: MonitorResult | None = None
    source_timeout_s: float = 0.0  # 精化 R3：> 0 时，点云时间戳过期 → 停车
    _held: dict[str, tuple[float, float]] = field(default_factory=dict)  # 区域 → (触发时刻, 缩放)

    def __post_init__(self) -> None:
        for z in self.zones:
            z.validate()

    @staticmethod
    def from_config(cfg: dict) -> CollisionMonitor:  # type: ignore[type-arg]
        zs = []
        for d in cfg.get("polygons", []):
            poly = d.get("points") or box(*d["box"])
            zs.append(
                Zone(
                    str(d["name"]),
                    str(d["action"]),
                    tuple((float(a), float(b)) for a, b in poly),
                    int(d.get("min_points", 3)),
                    float(d.get("slowdown_ratio", 0.4)),
                    float(d.get("time_before_collision", 1.2)),
                    float(d.get("sim_dt", 0.1)),
                    float(d.get("linear_limit", 0.2)),
                    float(d.get("angular_limit", 0.5)),
                    float(d.get("release_s", 0.0)),
                )
            )
        return CollisionMonitor(zs, source_timeout_s=float(cfg.get("source_timeout_s", 0.0)))

    @staticmethod
    def _limit_scale(z: Zone, cmd: tuple[float, float, float]) -> float:
        v = math.hypot(cmd[0], cmd[1])
        k = 1.0
        if v > z.linear_limit:
            k = min(k, z.linear_limit / v)
        if abs(cmd[2]) > z.angular_limit:
            k = min(k, z.angular_limit / abs(cmd[2]))
        return k

    @staticmethod
    def _inside(pts: np.ndarray, z: Zone) -> int:
        if len(pts) == 0:
            return 0
        x0, x1, y0, y1 = z.bbox  # 外接框预筛选
        m = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        if not m.any():
            return 0
        return int(points_in_polygon(pts[m], np.asarray(z.polygon, float)).sum())

    @staticmethod
    def scan_points(angles: np.ndarray, ranges: np.ndarray, max_range: float = 5.0) -> np.ndarray:
        a, r = np.asarray(angles, float), np.asarray(ranges, float)
        ok = np.isfinite(r) & (r > 0.02) & (r < max_range)
        return (
            np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], axis=1)
            if ok.any()
            else np.zeros((0, 2))
        )

    def _time_to_collision(
        self, z: Zone, pts: np.ndarray, cmd: tuple[float, float, float]
    ) -> float:
        """机器人外形沿 cmd 运动，第一次包含 ≥ min_points 个点的时间（点在机体系中反向运动等价）。"""
        vx, vy, wz = cmd
        if abs(vx) < 1e-6 and abs(vy) < 1e-6 and abs(wz) < 1e-6:
            return math.inf
        poly = np.asarray(z.polygon, float)
        x = y = th = 0.0
        steps = int(math.ceil(z.time_before_collision / z.sim_dt))
        for k in range(1, steps + 1):
            thm = th + wz * z.sim_dt / 2
            x += (math.cos(thm) * vx - math.sin(thm) * vy) * z.sim_dt
            y += (math.sin(thm) * vx + math.cos(thm) * vy) * z.sim_dt
            th += wz * z.sim_dt
            c, s = math.cos(th), math.sin(th)
            rel = pts - np.array([x, y])
            local = np.stack(
                [c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], axis=1
            )
            if int(points_in_polygon(local, poly).sum()) >= z.min_points:
                return (k - 1) * z.sim_dt
        return math.inf

    def process(
        self,
        cmd: Sequence[float],
        points: np.ndarray,
        stamp: float | None = None,
        now: float | None = None,
    ) -> MonitorResult:
        """`stamp`：点云采集时刻；`now`：当前时刻（二者都给且 `source_timeout_s > 0` 时检查过期；
        `release_s` 迟滞需要 `now`）。"""
        c = (float(cmd[0]), float(cmd[1]), float(cmd[2]))
        if (
            self.source_timeout_s > 0
            and stamp is not None
            and now is not None
            and now - stamp > self.source_timeout_s
        ):
            self.last = MonitorResult((0.0, 0.0, 0.0), "stale", "", 0.0)
            return self.last
        pts = np.asarray(points, float).reshape(-1, 2)
        best = MonitorResult(c)
        for z in self.zones:
            scale = 1.0
            if z.action == "approach":
                t = self._time_to_collision(z, pts, c)
                scale = 1.0 if not math.isfinite(t) else max(0.0, t / z.time_before_collision)
            elif self._inside(pts, z) >= z.min_points:
                if z.action == "stop":
                    scale = 0.0
                elif z.action == "slowdown":
                    scale = z.slowdown_ratio
                else:
                    scale = self._limit_scale(z, c)
            # 迟滞：最后一次触发之后 release_s 内保持触发时的动作（stop / slowdown 保持缩放；limit 保持上限）
            if z.release_s > 0 and now is not None:
                if scale < 1.0:
                    self._held[z.name] = (now, scale)
                elif z.name in self._held:
                    t_last, s_last = self._held[z.name]
                    if now - t_last <= z.release_s:
                        scale = self._limit_scale(z, c) if z.action == "limit" else s_last
                    else:
                        del self._held[z.name]
            if scale < best.scale:
                best = MonitorResult(c, z.action, z.name, scale)
        s = best.scale
        best.cmd = (c[0] * s, c[1] * s, c[2] * s)
        self.last = best
        return best
