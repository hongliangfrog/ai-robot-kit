"""3D 场景图世界模型（ADR-0023）：房间 → 支撑面（家具台面）→ 物体实例，外加空间关系。

产业界通用做法（Hydra、ConceptGraphs、HOV-SG、MoMa-LLM）：机器人把看到的一切组织成**可查询的结构化世界模型**，
语言模型不直接看像素，而是在场景图上做指代和规划（"餐桌上那个红的" → 实例 `obj_3`）。

- **支撑面**（`Surface`）：可以放东西的水平面（餐桌、柜台、书桌……），来自地图配置或建图时标注；
  每个支撑面有所属房间、附近的导航地点（机器人去哪里操作它）、中文别名；
- **物体实例**（`ObjectInstance`）：每个被分割出来的东西都有唯一 id、类别（可以是 "object"）、属性、位置、
  所在支撑面、最后看到时间；同类多个实例可以区分（"左边那个杯子"）；
- **关系**：`on`（物体在支撑面上，按位置落在台面范围 + 高度匹配推出）、`near`、左右（相对机器人视角）；
- **持久记忆**：物体被拿走 / 放下时更新；长时间没被再次看到的实例降低置信度（物体可能被人挪走）。

序列化为 JSON（`to_prompt_dict`）给语言模型；所有查询是确定性的，可单元测试。
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.errors import ConfigError
from emb_core.types import FloatArray
from emb_mapping.attributes import COLOR_ZH, SIZE_ZH, ObjectAttributes

GENERIC = "object"
_SIZE_RANK = {"small": 0, "medium": 1, "large": 2}


@dataclass(frozen=True)
class Surface:
    """可放置 / 可取物的水平面。`bounds_xy_m` = [xmin, ymin, xmax, ymax]，`z_m` = 台面高度。"""

    id: str
    bounds_xy_m: tuple[float, float, float, float]
    z_m: float
    room: str = ""
    place: str = ""  # 操作这个台面时机器人去的导航地点
    names: tuple[str, ...] = ()  # 中文 / 英文别名（"餐桌"、"桌子"、"dining table"）
    margin_m: float = 0.04  # 放置时离台面边缘的最小距离

    def contains_xy(self, x: float, y: float, pad: float = 0.02) -> bool:
        x0, y0, x1, y1 = self.bounds_xy_m
        return x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad

    @property
    def center_xy(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bounds_xy_m
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


@dataclass
class ObjectInstance:
    id: str
    category: str
    position_m: FloatArray
    attributes: ObjectAttributes | None
    score: float
    first_seen_s: float
    last_seen_s: float
    surface: str | None = None
    observations: int = 1
    held_by: str | None = None  # 被哪只手拿着
    category_votes: dict[str, float] = field(default_factory=dict)

    def describe_zh(self, cat_zh: Mapping[str, str] | None = None) -> str:
        noun = (cat_zh or {}).get(self.category, "" if self.category == GENERIC else self.category)
        return self.attributes.describe_zh(noun) if self.attributes else (noun or "东西")


@dataclass(frozen=True)
class SceneGraphConfig:
    association_radius_m: float = 0.08  # 同一实例两次观测的最大距离
    surface_height_tol_m: float = 0.08  # 物体底部与台面高度差在此范围内算"在上面"
    stale_after_s: float = 300.0  # 超过这么久没看到，置信度开始衰减
    min_score: float = 0.2
    max_objects: int = 200
    # 只把"放在已知支撑面上"的东西当作可操作物体（地面杂物、椅背、家具零件不进世界模型）
    require_surface: bool = True


class SceneGraph:
    """世界模型。线程不安全（由智能体单线程更新；服务线程只读快照）。"""

    def __init__(
        self, surfaces: Sequence[Surface] = (), config: SceneGraphConfig | None = None
    ) -> None:
        self.surfaces: dict[str, Surface] = {s.id: s for s in surfaces}
        self.config = config or SceneGraphConfig()
        self.objects: dict[str, ObjectInstance] = {}
        self._ids = itertools.count(1)
        # 时间维度（差距 §2 世界模型）：(时间, 实例 id, 类别, 从哪张台面, 到哪张台面)；None = 手里 / 未知
        self.history: list[tuple[float, str, str, str | None, str | None]] = []
        self.max_history = 1000
        # 可动部件（抽屉 / 门，emb_skills.articulated.Articulated），按 id
        self.articulated: dict[str, Any] = {}
        # 位置变化回调（长期记忆：memory.PlacementMemory.observe）
        self.on_surface_change: Any = None

    # ---------------------------------------------------------------- 构造

    @staticmethod
    def from_config(d: Mapping[str, Any]) -> SceneGraph:
        surfaces = []
        for sid, s in dict(d.get("surfaces") or {}).items():
            try:
                bx = [float(v) for v in s["bounds_xy_m"]]
                if len(bx) != 4:
                    raise ValueError("bounds_xy_m 需要 4 个数")
                surfaces.append(
                    Surface(
                        str(sid),
                        (bx[0], bx[1], bx[2], bx[3]),
                        float(s["z_m"]),
                        str(s.get("room", "")),
                        str(s.get("place", "")),
                        tuple(str(n) for n in s.get("names", ())),
                        float(s.get("margin_m", 0.04)),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigError(f"支撑面 {sid} 配置错误：{exc}") from exc
        cfg = SceneGraphConfig(**dict(d.get("config") or {}))
        return SceneGraph(surfaces, cfg)

    # ---------------------------------------------------------------- 更新

    def surface_of(self, p: FloatArray) -> str | None:
        """位置 p（物体中心）落在哪个支撑面上：水平在台面范围内，且高度在台面上方合理范围。"""
        best, best_dz = None, math.inf
        for s in self.surfaces.values():
            dz = float(p[2]) - s.z_m
            if (
                s.contains_xy(float(p[0]), float(p[1]))
                and -0.01 <= dz <= self.config.surface_height_tol_m
            ):
                if dz < best_dz:
                    best, best_dz = s.id, dz
        return best

    def _match(
        self, category: str, p: FloatArray, attrs: ObjectAttributes | None
    ) -> ObjectInstance | None:
        best, best_d = None, self.config.association_radius_m
        for o in self.objects.values():
            if o.held_by is not None:
                continue
            d = float(np.linalg.norm((o.position_m - p)[:2]))  # 水平距离：高度受可见表面影响大
            # 同一位置的不同类别（原型库与打标签器意见不一）仍可能是同一物体：颜色相同才合并
            same = o.category == category or GENERIC in (o.category, category)
            if attrs is not None and o.attributes is not None:
                a, b = attrs, o.attributes
                if not same:
                    same = a.color == b.color
                # 外观明显不同的不合并（相邻的两个东西不会被融合成一个"平均"实例）：
                # 颜色不同；或大小档不同且相距超过 3 cm（同一物体的大小档偶尔在边界上跳变，近处仍允许合并）
                if a.color != b.color or (_SIZE_RANK[a.size] != _SIZE_RANK[b.size] and d > 0.03):
                    same = False
            if same and d < best_d:
                best, best_d = o, d
        return best

    def observe(
        self,
        category: str,
        position_m: FloatArray,
        stamp_s: float,
        score: float,
        attributes: ObjectAttributes | None = None,
    ) -> ObjectInstance | None:
        if score < self.config.min_score:
            return None
        p = np.asarray(position_m, dtype=np.float64).reshape(3)
        if self.config.require_surface and self.surfaces and self.surface_of(p) is None:
            return None
        o = self._match(category, p, attributes)
        if o is None:
            if len(self.objects) >= self.config.max_objects:
                return None
            oid = f"obj_{next(self._ids)}"
            o = ObjectInstance(oid, category, p.copy(), attributes, score, stamp_s, stamp_s)
            o.category_votes[category] = score
            self.objects[oid] = o
        else:
            n = o.observations  # 0 = 刚 refresh 过：新观测直接替换
            o.position_m = (o.position_m * n + p) / (n + 1)
            o.observations = min(n + 1, 20)  # 限制权重，物体被挪动后能跟上
            o.last_seen_s = stamp_s
            o.score = max(o.score, score)
            o.category_votes[category] = o.category_votes.get(category, 0.0) + score
            specific = {k: v for k, v in o.category_votes.items() if k != GENERIC}
            o.category = max(specific, key=specific.__getitem__) if specific else GENERIC
            if attributes is not None:
                o.attributes = attributes
        self._set_surface(o, self.surface_of(o.position_m), stamp_s)
        return o

    def _set_surface(self, o: ObjectInstance, surface: str | None, stamp_s: float) -> None:
        """更新所在台面；变化时记入历史并通知长期记忆。"""
        if surface == o.surface:
            return
        if o.surface is not None or surface is not None:
            self.history.append((stamp_s, o.id, o.category, o.surface, surface))
            if len(self.history) > self.max_history:
                del self.history[: len(self.history) - self.max_history]
        o.surface = surface
        if surface is not None and callable(self.on_surface_change):
            try:
                self.on_surface_change(o.category, surface, stamp_s)
            except Exception:
                pass

    def moves_of(self, oid: str) -> list[tuple[float, str | None, str | None]]:
        """某个实例的移动历史 [(时间, 从, 到)]。"""
        return [(t, a, b) for t, i, _c, a, b in self.history if i == oid]

    def refresh(self, oid: str) -> None:
        """操作前"最后一米"重新观测：清掉历史融合权重，之后的观测直接覆盖位置。

        历史观测来自不同位置 / 不同时刻的定位估计，平均值与机器人**当前**坐标系之间有几厘米偏差；
        相机与手臂刚性装在同一底盘上，只用当前站位的新观测时定位误差互相抵消（抓取、放进容器前调用）。
        位置本身保留，用于和新观测关联。
        """
        o = self.objects.get(oid)
        if o is not None:
            o.observations = 0

    def mark_held(self, oid: str, arm: str) -> None:
        o = self.objects.get(oid)
        if o is not None:
            o.held_by = arm
            self._set_surface(o, None, o.last_seen_s)  # 历史里记下"从台面拿起"

    def mark_placed(self, oid: str, position_m: FloatArray, stamp_s: float) -> None:
        o = self.objects.get(oid)
        if o is None:
            return
        o.held_by = None
        o.position_m = np.asarray(position_m, dtype=np.float64).reshape(3).copy()
        o.last_seen_s = stamp_s
        o.observations = 1
        o.surface = None
        self._set_surface(o, self.surface_of(o.position_m), stamp_s)

    def forget(self, oid: str) -> None:
        self.objects.pop(oid, None)

    def forget_near(self, surface_id: str, keep: Iterable[str] = ()) -> int:
        """重新观察某个台面前清掉它上面的旧记忆（看不到了说明被拿走了）。"""
        keep = set(keep)
        gone = [
            o.id
            for o in self.objects.values()
            if o.surface == surface_id and o.held_by is None and o.id not in keep
        ]
        for oid in gone:
            del self.objects[oid]
        return len(gone)

    def clear(self) -> None:
        self.objects.clear()

    # ---------------------------------------------------------------- 查询

    def confidence(self, o: ObjectInstance, now_s: float) -> float:
        age = max(0.0, now_s - o.last_seen_s - self.config.stale_after_s)
        return float(o.score * math.exp(-age / max(self.config.stale_after_s, 1.0)))

    def visible_objects(self) -> list[ObjectInstance]:
        return [o for o in self.objects.values() if o.held_by is None]

    def on_surface(self, surface_id: str) -> list[ObjectInstance]:
        return [o for o in self.visible_objects() if o.surface == surface_id]

    def surface_by_name(self, name: str) -> Surface | None:
        n = name.strip().lower()
        for s in self.surfaces.values():
            if n == s.id.lower() or n in (x.lower() for x in s.names):
                return s
        return None

    def free_spot(
        self,
        surface_id: str,
        footprint_m: float = 0.06,
        prefer_xy: tuple[float, float] | None = None,
    ) -> FloatArray | None:
        """在支撑面上找一个空位（离已有物体 ≥ footprint，离边缘 ≥ margin）。优先靠近 `prefer_xy`（机器人一侧）。"""
        s = self.surfaces.get(surface_id)
        if s is None:
            return None
        x0, y0, x1, y1 = s.bounds_xy_m
        m = s.margin_m + footprint_m / 2
        xs = np.arange(x0 + m, x1 - m + 1e-9, 0.02)
        ys = np.arange(y0 + m, y1 - m + 1e-9, 0.02)
        if xs.size == 0 or ys.size == 0:
            return None
        X, Y = np.meshgrid(xs, ys)
        ok = np.ones_like(X, dtype=bool)
        for o in self.on_surface(surface_id):
            r = (
                footprint_m / 2
                + (max(o.attributes.dims_m[:2]) / 2 if o.attributes else 0.03)
                + 0.01
            )
            ok &= np.hypot(X - o.position_m[0], Y - o.position_m[1]) > r
        if not ok.any():
            return None
        tx, ty = prefer_xy if prefer_xy is not None else s.center_xy
        d = np.where(ok, np.hypot(X - tx, Y - ty), np.inf)
        iy, ix = np.unravel_index(int(np.argmin(d)), d.shape)
        return np.array([float(X[iy, ix]), float(Y[iy, ix]), s.z_m])

    # ---------------------------------------------------------------- 给语言模型

    def to_prompt_dict(
        self, now_s: float = 0.0, cat_zh: Mapping[str, str] | None = None
    ) -> dict[str, Any]:
        """紧凑的结构化描述（中文），供语言模型规划 / 指代消解。"""
        objs = []
        for o in sorted(self.objects.values(), key=lambda o: o.id):
            a = o.attributes
            objs.append(
                {
                    "id": o.id,
                    "类别": (cat_zh or {}).get(o.category, o.category),
                    "描述": o.describe_zh(cat_zh),
                    "颜色": COLOR_ZH.get(a.color, a.color) if a else None,
                    "大小": SIZE_ZH.get(a.size, a.size) if a else None,
                    "在": o.surface,
                    "手里": o.held_by,
                    "位置": [round(float(v), 2) for v in o.position_m],
                    "置信度": round(self.confidence(o, now_s), 2),
                }
            )
        return {
            "支撑面": {
                s.id: {"名称": list(s.names), "房间": s.room} for s in self.surfaces.values()
            },
            "物体": objs,
        }
