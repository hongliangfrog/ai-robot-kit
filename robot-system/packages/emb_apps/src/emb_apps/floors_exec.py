"""多楼层执行（`emb_mapping.floors` 的执行层）。

    fx = FloorExecutor(service, floorset, maps)   # maps: 楼层 → OccupancyGrid（启动时加载）
    fx.go("bedroom", "2F")                        # 跨层：去换乘点 → 等人帮忙 → 换地图 → 重定位 → 去目标

- 换层时机器人停在换乘点，播报提示（"请帮我按电梯…到了之后点'已到达'"），服务事件 `floor_transition`，
  控制台显示"已到达另一层"按钮 / 语音说"到了" → `arrived()`；
- 等待期间不执行其他任务；超时（默认 10 分钟）→ 失败 `floor_transition_timeout`（机器人仍在原楼层）；
- 到达后：规划器 / 定位器切到目标楼层地图，在目标楼层的换乘点重定位；失败 → `relocalize_failed`（需要人工定位）；
- 地点表切换为目标楼层的地点。
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import Any

from emb_core.interfaces import SkillResult, SkillStatus
from emb_mapping.floors import FloorSet, RouteLeg


class FloorExecutor:
    def __init__(
        self, service: Any, floors: FloorSet, maps: Mapping[str, Any], wait_s: float = 600.0
    ) -> None:
        self.service = service
        self.floors = floors
        self.maps = dict(maps)
        self.wait_s = float(wait_s)
        self._arrived = threading.Event()
        self.waiting: str | None = None
        # 平台缺口 G7：楼宇电梯接口（emb_apps.building.ElevatorRide）；None = 旧行为（请人帮忙）
        # elevator_cfg: {"elevator": 电梯编号, "inside": 轿厢内地点名（每层地图都要有这个地点）}
        self.elevator: Any = None
        self.elevator_cfg: dict[str, str] = {}
        self.last_auto_reason = ""
        # 集成待办 P2-4：楼宇网关状态（product.attach_floors 设置，装配清单读取）
        self.gateway_configured = False
        self.gateway_connected = False
        self.gateway_error = ""

    def _auto_elevator(self, dst: str) -> bool:
        a = self.service.agent
        src = self.floors.current
        inside = self.elevator_cfg.get("inside", "elevator_inside")
        tr = next(
            (
                t
                for t in self.floors.transitions
                if t.kind == "elevator" and src in t.ports and dst in t.ports
            ),
            None,
        )
        if (
            tr is None
            or inside not in self.floors.floors[src].places
            or inside not in self.floors.floors[dst].places
        ):
            self.last_auto_reason = "elevator_config_incomplete"
            return False

        def switch(floor: str) -> bool:
            self._switch(floor)
            loc = a.localizer
            if loc is None:
                return True
            p = self.floors.floors[floor].places[inside]
            loc.set_pose(p)
            return bool(loc.relocalize([p]))

        ride = self.elevator
        ride.navigate = lambda place: bool(a.navigate(place).ok)
        ride.switch_floor = switch
        ok, why = ride.ride(self.elevator_cfg.get("elevator", "1"), src, dst, inside, tr.ports[dst])
        self.last_auto_reason = why
        self.service._event("elevator_auto", ok=ok, reason=why, target=dst)
        return bool(ok)

    def arrived(self) -> bool:
        if self.waiting is None:
            return False
        self._arrived.set()
        return True

    def _switch(self, floor: str) -> None:
        from emb_apps.product import swap_static_map

        grid = self.maps[floor]
        # 换楼层不写地图文件（每层地图各自管理）：临时去掉保存路径
        saved = getattr(self.service, "map_yaml", None)
        dd = getattr(self.service, "product_data_dir", None)
        self.service.map_yaml, self.service.product_data_dir = None, None
        try:
            swap_static_map(self.service, grid)
        finally:
            self.service.map_yaml, self.service.product_data_dir = saved, dd
        if self.service.map_updater is not None:
            self.service.map_updater.grid = grid
            self.service.map_updater.cells.clear()
        a = self.service.agent
        a.places.clear()
        a.places.update(self.floors.floors[floor].places)
        self.floors.current = floor

    def _leg(self, leg: RouteLeg) -> SkillResult:
        a = self.service.agent
        if leg.action == "navigate_to":
            r: SkillResult = a.navigate(leg.arg)
            return r
        if leg.action == "transition":
            kind, dst = leg.arg.split(":", 1)
            if kind == "elevator" and self.elevator is not None:
                try:
                    if self._auto_elevator(dst):
                        return SkillResult(SkillStatus.SUCCEEDED, "elevator_auto")
                except Exception as exc:  # 接口异常：回退为请人帮忙
                    self.last_auto_reason = f"error: {exc}"
                a.say("自动乘梯没有成功，需要帮忙")
            msg = self.floors.transition_prompt(leg)
            self.waiting = leg.arg
            self._arrived.clear()
            a.say(msg)
            self.service._event("floor_transition", target=leg.arg, prompt=msg)
            a.emit("service", event="floor_transition", target=leg.arg)
            try:
                if not self._arrived.wait(self.wait_s):
                    return SkillResult(SkillStatus.FAILED, "floor_transition_timeout")
            finally:
                self.waiting = None
            return SkillResult(SkillStatus.SUCCEEDED, "arrived")
        if leg.action == "relocalize":
            if self.floors.current != leg.floor:
                self._switch(leg.floor)
            port = self.floors.floors[leg.floor].places[leg.arg]
            loc = a.localizer
            if loc is None:
                return SkillResult(SkillStatus.SUCCEEDED, "no_localizer")
            loc.set_pose(port)
            ok = bool(loc.relocalize([port]))
            self.service._event(
                "relocalize", ok=ok, x=port.x_m, y=port.y_m, yaw=port.yaw_rad, floor=leg.floor
            )
            return SkillResult(
                SkillStatus.SUCCEEDED if ok else SkillStatus.FAILED,
                "relocalized" if ok else "relocalize_failed",
            )
        return SkillResult(SkillStatus.FAILED, f"unknown_leg: {leg.action}")

    def go(self, place: str, floor: str | None = None) -> SkillResult:
        legs = self.floors.route(place, floor)
        for leg in legs:
            r = self._leg(leg)
            if not r.ok:
                return r
        return SkillResult(SkillStatus.SUCCEEDED, "reached")
