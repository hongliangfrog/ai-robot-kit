"""多楼层地图（能力盘点 §不具备 5：多层楼）。

轮式底盘不能爬楼梯。产品上的多楼层 = **每层一张地图 + 换层方式**：
- `elevator`：电梯（机器人进电梯，等人按按钮或通过接口呼梯；到达后在对应楼层的电梯口重定位）；
- `carry`：人把机器人搬到另一层（到达后在该层的"放置点"重定位）。

本模块只管数据与路由（纯逻辑，可测）：
- `FloorSet`：楼层 → 地图文件 + 地点；跨层"换乘点"（每层的电梯口 / 放置点）；
- `route(from_floor, from_place, to_floor, to_place)` → 分段计划：
  [(floor, navigate_to 换乘点), (transition, 方式), (floor2, relocalize 换乘点), (floor2, navigate_to 目标)]；
- 楼梯口等危险区域在每层地图里标为占据（`hazard_boxes`），导航规划不会靠近。

执行由应用层完成（切换 `ScanAwarePlanner` / `ScanMatchLocalizer` 的地图并在换乘点重定位）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from emb_core.errors import ConfigError, PlanningError
from emb_core.types import Pose2D


@dataclass(frozen=True)
class Floor:
    name: str
    map_yaml: str
    places: Mapping[str, Pose2D]
    hazard_boxes: tuple[tuple[float, float, float, float], ...] = ()


@dataclass(frozen=True)
class Transition:
    kind: str  # elevator / carry
    ports: Mapping[str, str]  # 楼层 → 该层的换乘地点名（必须在该层 places 里）
    note: str = ""


@dataclass(frozen=True)
class RouteLeg:
    floor: str
    action: str  # navigate_to / transition / relocalize
    arg: str


@dataclass
class FloorSet:
    floors: dict[str, Floor] = field(default_factory=dict)
    transitions: list[Transition] = field(default_factory=list)
    current: str = ""

    @staticmethod
    def from_config(d: Mapping[str, Any], root: Path | None = None) -> FloorSet:
        fs = FloorSet()
        for name, f in dict(d.get("floors") or {}).items():
            try:
                places = {
                    k: Pose2D(float(p["x_m"]), float(p["y_m"]), float(p.get("yaw_rad", 0.0)))
                    for k, p in dict(f.get("places") or {}).items()
                }
                boxes = tuple(tuple(float(v) for v in b) for b in f.get("hazard_boxes", ()))
                fs.floors[str(name)] = Floor(str(name), str(f["map"]), places, boxes)  # type: ignore[arg-type]
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigError(f"楼层 {name} 配置错误：{exc}") from exc
        for t in d.get("transitions", ()):
            tr = Transition(
                str(t["kind"]),
                {str(k): str(v) for k, v in dict(t["ports"]).items()},
                str(t.get("note", "")),
            )
            if tr.kind not in ("elevator", "carry"):
                raise ConfigError(f"换层方式只能是 elevator / carry：{tr.kind}")
            for fl, port in tr.ports.items():
                if fl not in fs.floors or port not in fs.floors[fl].places:
                    raise ConfigError(f"换乘点 {fl}/{port} 不存在")
            fs.transitions.append(tr)
        fs.current = str(d.get("initial", next(iter(fs.floors), "")))
        return fs

    def locate_place(self, place: str, floor: str | None = None) -> str:
        """地点在哪一层（优先当前层；"2楼卧室"这类由调用方拆开）。"""
        order = [floor] if floor else [self.current] + [f for f in self.floors if f != self.current]
        for f in order:
            if f in self.floors and place in self.floors[f].places:
                return f
        raise PlanningError(f"没有地点 {place}")

    def route(self, to_place: str, to_floor: str | None = None) -> list[RouteLeg]:
        dst = self.locate_place(to_place, to_floor)
        if dst == self.current:
            return [RouteLeg(dst, "navigate_to", to_place)]
        tr = next((t for t in self.transitions if self.current in t.ports and dst in t.ports), None)
        if tr is None:
            raise PlanningError(f"{self.current} 与 {dst} 之间没有换层方式")
        return [
            RouteLeg(self.current, "navigate_to", tr.ports[self.current]),
            RouteLeg(self.current, "transition", f"{tr.kind}:{dst}"),
            RouteLeg(dst, "relocalize", tr.ports[dst]),
            RouteLeg(dst, "navigate_to", to_place),
        ]

    def transition_prompt(self, leg: RouteLeg) -> str:
        kind, dst = leg.arg.split(":", 1)
        if kind == "elevator":
            return f"我要去 {dst}，请帮我按电梯，到了之后说“到了”"
        return f"我要去 {dst}，请把我搬到 {dst} 的放置点，放好后说“到了”"
