"""轮式双臂人形机器人的整机应用组装（ADR-0020）：自主导航 + 感知建图 + 双臂操作 + 任务规划执行。

    agent = build_agent(session, nav_cfg, config_root)
    agent.explore(["table", "counter"])           # 巡视：导航到各地点，用头部相机建语义地图
    result = agent.run("把红色方块放到碗里")       # 自然语言 → 规划 → 校验 → 执行（navigate_to / pick / place）

数据流（与真机相同，只有设备与感知替身不同）：

    激光雷达 ─┐                                   ┌→ Navigator（A* + 纯追踪 + 防撞）→ SafeBase → 底盘
    底盘里程计 ┴→ 定位（仿真：里程计 / 真值；真机：SLAM）┤
    头部 RGB-D → 检测器 → 深度反投影 → 语义地图 ─────┴→ 操作技能（选臂 → IK 轨迹 → ControlLoop → 安全链）→ 双臂
    指令 → 规则 / 大模型规划器 → 计划校验 → TaskExecutor ─→ 技能

物体真值（`SimScene`）只用于**判定任务是否完成**和评测，技能与规划只使用感知得到的语义地图（ADR-0016）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.config import load_yaml
from emb_core.errors import ConfigError, PlanningError
from emb_core.geometry import Transform
from emb_core.interfaces import SkillResult, SkillStatus
from emb_core.log import get_logger
from emb_core.types import Pose2D
from emb_mapping.occupancy import Box2D, OccupancyGrid
from emb_mapping.planning import GridPlanner, PlannerConfig
from emb_mapping.projection import detection_to_map, mask_to_map
from emb_mapping.semantic_map import ObjectMap
from emb_skills.manipulation import ArmModel, ManipConfig, ManipulationSkills
from emb_skills.navigation import FollowerConfig, NavConfig, NavigateSkill, Navigator, PathFollower
from emb_task.catalog import SkillCatalog
from emb_task.executor import TaskExecutor, TaskResult
from emb_task.rule_planner import RuleBasedPlanner

_log = get_logger(__name__)

# 每回合生命周期（复位、开机重定位、遥测、判定）在 humanoid_lifecycle.py；这里继续导出，旧的导入路径不变
from emb_apps.humanoid_lifecycle import (  # noqa: E402
    STOW_RAD,
    attach_telemetry,
    reset_agent,
    reset_world,
    start_on_robot,
    task_success,
)

__all__ = [
    "STOW_RAD",
    "HumanoidAgent",
    "RobotFrames",
    "ScanAwarePlanner",
    "attach_telemetry",
    "build_agent",
    "build_map",
    "reset_agent",
    "reset_world",
    "start_on_robot",
    "task_success",
]


# ---------------------------------------------------------------- 地图


def build_map(scene: Any, map_cfg: Mapping[str, Any]) -> OccupancyGrid:
    """仿真"完美建图"：场景静态碰撞几何投影成占据栅格（真机上由 SLAM 建图导出 PGM，用 `from_pgm` 读取）。"""
    rects = scene.static_footprints(map_cfg.get("z_band_m", [0.03, 1.6]))
    boxes = [Box2D(*r) for r in rects]
    return OccupancyGrid.from_boxes(
        boxes, map_cfg["bounds_xy_m"], float(map_cfg.get("resolution_m", 0.05))
    )


class ScanAwarePlanner(GridPlanner):
    """在静态地图基础上叠加激光扫描到的新障碍（每次 add_scan 重建膨胀层）。"""

    def __init__(
        self, grid: OccupancyGrid, config: PlannerConfig, max_range_m: float = 3.0
    ) -> None:
        super().__init__(grid, config)
        self._static = grid.copy()
        self._max_range = float(max_range_m)

    def add_scan(self, pose_xyyaw: Sequence[float], angles: np.ndarray, ranges: np.ndarray) -> None:
        """把扫描到的障碍叠加到**静态地图**上（临时层：每次调用都从静态地图重建，行人走开后不残留）。"""
        g = self._static.copy()
        g.mark_scan(pose_xyyaw, angles, ranges, self._max_range)
        g.clear_disk(float(pose_xyyaw[0]), float(pose_xyyaw[1]), self.config.robot_radius_m)
        GridPlanner.__init__(self, g, self.config)


# ---------------------------------------------------------------- 本体坐标系


class RobotFrames:
    """由**估计的**底盘位姿 × 固定外参得到相机、机械臂基座在地图中的位姿（真机做法：定位 × URDF / 标定外参）。

    外参在组装时从模型读一次（相当于 URDF + 标定结果），之后运行时只用定位估计，不再读仿真真值。
    这样里程计漂移会真实地影响感知投影和操作，定位模块的作用才能被评测出来。
    """

    def __init__(self, extrinsics: Mapping[str, np.ndarray], base_pose: Any) -> None:
        self.extrinsics = {k: np.asarray(v, dtype=np.float64) for k, v in extrinsics.items()}
        self.base_pose = base_pose  # () -> Pose2D（地图系）

    def T_map_chassis(self) -> np.ndarray:
        p = self.base_pose()
        c, s_ = math.cos(p.yaw_rad), math.sin(p.yaw_rad)
        T = np.eye(4)
        T[:2, :2] = [[c, -s_], [s_, c]]
        T[0, 3], T[1, 3] = p.x_m, p.y_m
        return T

    def T_map(self, frame: str) -> np.ndarray:
        return self.T_map_chassis() @ self.extrinsics[frame]

    @staticmethod
    def from_scene(scene: Any, arms: Sequence[str], camera: str, base_pose: Any) -> RobotFrames:
        T_w_ch = np.asarray(scene.T_world_base("__chassis__"))
        inv = np.linalg.inv(T_w_ch)
        ext = {a: inv @ np.asarray(scene.T_world_base(a)) for a in arms}
        ext[camera] = inv @ np.asarray(scene.T_world_camera(camera))
        return RobotFrames(ext, base_pose)


# ---------------------------------------------------------------- 整机


@dataclass
class HumanoidAgent:
    session: Any
    navigator: Navigator
    nav_skill: NavigateSkill
    manip: ManipulationSkills
    object_map: ObjectMap
    detector: Any
    planner: GridPlanner
    places: dict[str, Pose2D]
    executor: TaskExecutor | None = None
    perception_cfg: dict[str, Any] = field(default_factory=dict)
    gt_detector: Any = None  # 仿真分割替身：只用于物体注册与感知评测，不给技能用
    frames: RobotFrames | None = None
    localizer: Any = None  # ScanMatchLocalizer（localization.mode = scan 时）
    battery: Any = None  # SimBattery（仿真）/ BMS 适配（真机）
    pedestrians: dict[str, Any] = field(default_factory=dict)
    telemetry: Any = None  # emb_data.telemetry.TelemetryWriter，可选
    platform: Any = None  # emb_apps.platform.Platform（sim / real）
    base_move: Any = None
    dock_controller: Any = (
        None  # emb_skills.docking.DockingController（充电桩 V 形标识闭环对准，可选）
    )
    dock_cfg: dict[str, float] = field(
        default_factory=lambda: {
            "forward_m": 0.22,
            "forward_tol_m": 0.05,
            "lateral_tol_m": 0.07,
            "max_move_m": 0.4,
            "min_clearance_m": 0.04,
        }
    )
    # 放置后视觉确认（ADR-0030）：放进容器类目标（place_targets 里写了 object 的）后，手臂收拢让开视野，
    # 头部相机重新找被放下的物体，水平距离容器中心 ≤ radius_m 才算完成。unseen_fails = 1 时没看到物体也报失败。
    place_verify: dict[str, float] = field(
        default_factory=lambda: {
            "enabled": 1.0,
            "radius_m": 0.06,
            "frames": 3.0,
            "unseen_fails": 1.0,
        }
    )
    place_containers: dict[str, str] = field(default_factory=dict)  # 放置地点 → 容器物体类别
    log: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- 力觉（集成待办 P2-3）

    def wrench(self, sensor: str | None = None) -> Any:
        """六维力读数（`emb_hal.ft_sensor.Wrench`）；没有力传感器返回 None。

        `sensor` 为空时：只有一个传感器则用它；有多个时必须指定（避免用错手腕）。
        力控技能（force_skills / impedance）从这里取数；返回 None 时应报 `no_force_sensor`，不假装成功。
        """
        robot = self.session.robot
        inner = getattr(robot, "inner", robot)
        sensors = dict(getattr(inner, "ft_sensors", None) or {})
        if not sensors:
            return None
        if sensor is None:
            if len(sensors) > 1:
                raise ValueError(f"有多个力传感器 {sorted(sensors)}，请指定 sensor")
            sensor = next(iter(sensors))
        if sensor not in sensors:
            return None
        return sensors[sensor].read()

    def force_overloaded(self, sensor: str | None = None) -> bool:
        """力传感器是否处于过载锁存（迭代 v14）。没有传感器时 False。"""
        robot = self.session.robot
        sensors = dict(getattr(getattr(robot, "inner", robot), "ft_sensors", None) or {})
        if not sensors:
            return False
        if sensor is None:
            return any(bool(getattr(s, "overloaded", False)) for s in sensors.values())
        s = sensors.get(sensor)
        return bool(getattr(s, "overloaded", False)) if s is not None else False

    def force_reader(self, sensor: str | None = None) -> Any:
        """给 `emb_skills.force_skills`（guarded_move / wipe / peg_in_hole）的 `read_force` 回调。

        没有力传感器时抛 `HardwareError("no_force_sensor")`，而不是返回零力——
        零力会让守护移动一直前进直到行程上限，看起来像"没碰到"，实际是没有感知。
        """
        from emb_core.errors import HardwareError

        if self.wrench(sensor) is None:
            raise HardwareError("no_force_sensor")

        def read() -> np.ndarray:
            w = self.wrench(sensor)
            if w is None:
                raise HardwareError("no_force_sensor")
            if self.force_overloaded(sensor):
                # 迭代 v14：过载锁存后不再给力控技能读数——继续压只会更糟；需要人工卸载后 reset_overload()
                raise HardwareError("force_overload")
            return np.asarray(w.force_n, float)

        return read

    # ---------------------------------------------------------------- 感知

    def T_world_cam(self) -> Transform:
        """头部相机在世界系的位姿（光学坐标系：x 右、y 下、z 前）。真机上由底盘定位 × 标定的外参得到。"""
        assert self.frames is not None
        return Transform.from_matrix(self.frames.T_map("head_cam"))

    def perceive(self) -> list[tuple[str, np.ndarray]]:
        """头部相机一帧：检测 → 深度定位 → 融合进语义地图。返回本次观测到的（类别，地图坐标）。"""
        obs = self.session.robot.read_observation()
        frame = obs.images["head"]
        max_w = self.perception_cfg.get("max_width_px")
        if max_w:
            from emb_mapping.rgbd_detector import downsample_frame

            frame = downsample_frame(frame, int(max_w))
        T = self.T_world_cam()
        seen = []
        held = {h for h in self.manip.holding.values() if h}
        for det in self.detector.detect(frame):
            if det.label in held or det.label == "unknown":
                continue  # 手中的物体、未注册的物体不进操作用的语义地图
            p = mask_to_map(det, frame, T)
            if p is None:
                # 没有掩码时退回"框中心深度"：测到的是朝向相机的表面，沿视线方向补到物体中心附近
                p = detection_to_map(det, frame, T)
                if p is None:
                    continue
                ray = p - T.translation_m
                ray /= max(np.linalg.norm(ray), 1e-9)
                p = p + ray * float(self.perception_cfg.get("surface_to_center_m", 0.0))
            self.object_map.observe(det.label, p, obs.stamp_s, det.score)
            seen.append((det.label, p))
        if seen and self.telemetry is not None:
            self.emit(
                "perception",
                detections=[
                    {"label": lab, "xyz": [round(float(v), 4) for v in q]} for lab, q in seen
                ],
            )
        return seen

    def look_around(self, frames: int = 3) -> list[tuple[str, np.ndarray]]:
        out = []
        for _ in range(frames):
            out += self.perceive()
            self.session.clock.sleep_until_s(self.session.clock.now_s() + 0.1)
        return out

    def locate(self, label: str) -> np.ndarray | None:
        found = self.object_map.query(label)
        return None if not found else np.asarray(found[0].position_m, dtype=np.float64)

    # ---------------------------------------------------------------- 行为

    def say(self, msg: str) -> None:
        self.log.append(msg)
        _log.info(msg)

    def emit(self, kind: str, **fields: Any) -> None:
        """写一条遥测事件（没有配置遥测时什么都不做）。"""
        if self.telemetry is not None:
            self.telemetry.emit(kind, **fields)

    def _skill_event(self, name: str, arg: str, r: SkillResult) -> None:
        if self.telemetry is None:
            return
        info = {
            k: v
            for k, v in dict(r.info).items()
            if isinstance(v, (int, float, str, bool)) or v is None
        }
        est = self.navigator.pose()
        self.emit(
            "skill",
            phase="end",
            name=name,
            arg=arg,
            status=r.status.value,
            reason=r.reason,
            duration_s=r.duration_s,
            x=est.x_m,
            y=est.y_m,
            **info,
        )
        if self.battery is not None:
            self.emit("battery", soc=self.battery.soc(), charging=self.battery.charging)

    def navigate(self, target: str) -> SkillResult:
        stow = self.manip.stow()
        if not stow.ok:
            return stow
        r = self.nav_skill.execute({"target": target})
        self._skill_event("navigate_to", target, r)
        self.say(
            f"导航 → {target}：{r.status.value}（{r.reason}），路径 {r.info.get('path_length_m', 0):.2f} m，"
            f"终点误差 {r.info.get('final_error_m', float('nan')) * 100:.1f} cm，重规划 {r.info.get('replans', 0)} 次"
        )
        if r.ok:
            seen = self.look_around()
            if seen:
                labels = sorted({s[0] for s in seen})
                self.say(f"  看到：{', '.join(labels)}")
        return r

    def explore(self, targets: Sequence[str]) -> None:
        for t in targets:
            self.navigate(t)

    def dock(self, arm: str, p_world: np.ndarray) -> SkillResult | None:
        """操作前的停靠微调：底盘相对移动，让目标落在该手臂正前方的舒适工作区。

        导航终点是"地点"的名义位姿，目标物体可能偏在另一侧（例如左手拿着东西、碗在右边），
        或者定位漂移让机器人停偏。用里程计做短距离相对移动（局部精度高），前进量受激光前方净空限制。
        返回 None 表示不需要移动。
        """
        c = self.dock_cfg
        assert self.frames is not None
        T = self.frames.T_map(arm)
        p = (np.linalg.inv(T) @ np.append(np.asarray(p_world, float), 1.0))[:3]
        dx, dy = float(p[0]) - c["forward_m"], float(p[1])
        if abs(dx) < c["forward_tol_m"] and abs(dy) < c["lateral_tol_m"]:
            return None
        want_dy = dy
        if self.navigator.scan is not None:
            # 每个移动方向按激光净空限幅（前方台面、侧面椅子），避免停靠时撞上家具
            angles, ranges = self.navigator.scan()
            r0 = self.navigator.config.robot_radius_m + c["min_clearance_m"]

            def room(direction: float) -> float:
                rel = np.abs(
                    np.vectorize(lambda a: math.atan2(math.sin(a), math.cos(a)))(angles - direction)
                )
                sector = ranges[rel <= 0.5]
                return max(0.0, float(np.min(sector)) - r0) if sector.size else math.inf

            dx = min(dx, room(0.0)) if dx > 0 else max(dx, -room(math.pi))
            dy = min(dy, room(math.pi / 2)) if dy > 0 else max(dy, -room(-math.pi / 2))
            # 横移被家具挡住、剩下的侧向偏差仍超出容差（单臂物体在手臂另一侧时常见）：改为原地转身（ADR-0030）。
            # 横移够得着时仍然横移：每次都转身时夹爪以斜角接近物体，30 次验证评测里 seen 条件 6/10（原来 82%），抓空增多。
            # 默认关（dock.rotate_lateral: 1 打开）：单臂 150 次评测里需要停靠的试验 61/104，与横移版 58/103 无差别，
            # 双臂集成测试里转身后抓空（双臂本可以换另一条臂）
            if c.get("rotate_lateral", 0.0) and abs(want_dy - dy) >= c["lateral_tol_m"]:
                rot = self._dock_by_rotation(arm, np.asarray(p_world, float))
                if rot is not None:
                    return rot
            if abs(dx) < 0.005 and abs(dy) < 0.005:
                return None
        n = math.hypot(dx, dy)
        if n > c["max_move_m"]:
            dx, dy = dx * c["max_move_m"] / n, dy * c["max_move_m"] / n
        r = self.base_move.execute({"dx_m": dx, "dy_m": dy, "dyaw_rad": 0.0})
        # 底盘微调按 1 cm 收敛，贴着台面时最后几毫米常磨到超时（J3：pick: dock_failed: timeout）；
        # 停靠本身只要求在 dock 容差内（forward_tol_m），剩余误差不到它的一半就算停好了
        if (
            not r.ok
            and r.reason == "timeout"
            and float(r.info.get("error_m", math.inf)) <= 0.5 * c["forward_tol_m"]
        ):
            r = SkillResult(
                SkillStatus.SUCCEEDED, "reached_within_dock_tolerance", r.duration_s, dict(r.info)
            )
        self.say(
            f"  停靠微调（{arm} 臂）：前 {dx * 100:+.1f} cm，左 {dy * 100:+.1f} cm → {r.status.value}"
        )
        return r

    def _dock_by_rotation(self, arm: str, p_world: np.ndarray) -> SkillResult | None:
        """侧向偏差大时原地转身（ADR-0030），而不是横移。

        单臂装在底盘一侧：物体落在另一侧时要横移 20 cm 以上，餐桌边的椅子让激光净空把横移限到几厘米，
        剩下的偏差第二次停靠时超时（单臂 150 次评测：shifted 条件下物体在手臂另一侧时 8/27）。
        圆形底盘原地转动不改变占地（手臂收拢在底盘外廓内，ADR-0020），只需要转过 θ 让目标落到手臂正前方：
        目标在底盘系的极坐标 (r, φ)，臂基座横向偏置 m_y，转后目标横坐标等于 m_y ⇔ θ = φ − asin(m_y / r)；
        再沿新朝向前后移动补齐前向距离（前后方向按激光净空限幅）。返回 None 表示不适用（目标太近、转角太大）。
        """
        c = self.dock_cfg
        assert self.frames is not None
        q = (np.linalg.inv(self.frames.T_map_chassis()) @ np.append(p_world, 1.0))[:2]
        ext = self.frames.extrinsics[arm]
        mx, my = float(ext[0, 3]), float(ext[1, 3])
        r, phi = float(np.hypot(*q)), math.atan2(float(q[1]), float(q[0]))
        if r <= abs(my) + 0.05:
            return None
        theta = phi - math.asin(my / r)
        theta = math.atan2(math.sin(theta), math.cos(theta))
        if abs(theta) > c.get("rotate_max_rad", 0.8):
            return None
        fwd = math.sqrt(r * r - my * my) - mx - c["forward_m"]
        if self.navigator.scan is not None and abs(fwd) > 0.005:
            angles, ranges = self.navigator.scan()
            r0 = self.navigator.config.robot_radius_m + c["min_clearance_m"]
            heading = theta if fwd > 0 else theta + math.pi
            rel = np.abs(np.arctan2(np.sin(angles - heading), np.cos(angles - heading)))
            sector = ranges[rel <= 0.5]
            room = max(0.0, float(np.min(sector)) - r0) if sector.size else math.inf
            fwd = math.copysign(min(abs(fwd), room), fwd)
        fwd = math.copysign(min(abs(fwd), c["max_move_m"]), fwd)
        r_move: SkillResult = self.base_move.execute(
            {"dx_m": fwd * math.cos(theta), "dy_m": fwd * math.sin(theta), "dyaw_rad": theta}
        )
        if (
            not r_move.ok
            and r_move.reason == "timeout"
            and float(r_move.info.get("error_m", math.inf)) <= 0.5 * c["forward_tol_m"]
        ):
            r_move = SkillResult(
                SkillStatus.SUCCEEDED,
                "reached_within_dock_tolerance",
                r_move.duration_s,
                dict(r_move.info),
            )
        self.say(
            f"  停靠微调（{arm} 臂，转身）：转 {math.degrees(theta):+.1f}°，前 {fwd * 100:+.1f} cm → {r_move.status.value}"
        )
        return r_move

    def _with_docking(self, action: Any, arm_and_target: Any) -> SkillResult:
        """先直接执行；手臂够不到（规划阶段报 unreachable，尚未运动）时底盘停靠微调后重试一次。"""
        r = action()
        if r.ok or not r.reason.startswith("unreachable"):
            return r
        arm, p = arm_and_target()
        if arm is None or p is None:
            return r
        d = self.dock(arm, p)
        if d is None:
            return r
        if not d.ok:
            return SkillResult(SkillStatus.FAILED, f"dock_failed: {d.reason}", d.duration_s)
        self.look_around(2)
        return action()

    def pick(self, label: str) -> SkillResult:
        self.look_around(2)

        def target() -> tuple[str | None, np.ndarray | None]:
            p = self.locate(label)
            try:
                return (self.manip.choose_arm(p) if p is not None else None), p
            except Exception:  # 没有空闲手臂
                return None, p

        r = self._with_docking(lambda: self.manip.pick(label), target)
        self._skill_event("pick", label, r)
        self.say(f"抓取 {label}：{r.status.value}（{r.reason}），手臂 {r.info.get('arm', '-')}")
        return r

    def place(self, location: str) -> SkillResult:
        # 放之前先确认手里真有东西（夹紧后看夹爪开度）。M1 50 次评测（2026-10-29）里有 4 次：抓取报成功、
        # 方块其实留在桌上或半路掉了，放置照常执行并报"完成"。现在这种情况如实报 dropped_in_transit。
        held_arm = next((a for a, h in self.manip.holding.items() if h), None)
        if (
            held_arm is not None
            and self.manip.holding_check is not None
            and not self.manip.still_holding(held_arm)
        ):
            obj = self.manip.holding[held_arm]
            self.manip.holding[held_arm] = None
            r = SkillResult(
                SkillStatus.FAILED, "dropped_in_transit", info={"arm": held_arm, "object": obj}
            )
            self._skill_event("place", location, r)
            self.say(f"放置 → {location}：failed（手里的 {obj} 不见了）")
            return r
        self.look_around(2)

        def target() -> tuple[str | None, np.ndarray | None]:
            arm = next((a for a, h in self.manip.holding.items() if h), None)
            fn = self.manip.place_targets.get(location)
            return arm, (fn() if fn is not None else None)

        r = self._with_docking(lambda: self.manip.place(location), target)
        if r.ok and location in self.place_containers and self.place_verify.get("enabled", 0.0):
            r = self._verify_place(
                str(r.info.get("object", "")), self.place_containers[location], r
            )
        self._skill_event("place", location, r)
        self.say(f"放置 → {location}：{r.status.value}（{r.reason}）")
        return r

    def _verify_place(self, obj: str, container: str, r: SkillResult) -> SkillResult:
        """放置后确认物体在容器里（ADR-0030）。机械动作报成功不等于物体到位：单臂 150 次评测里有 3 次
        放置报完成、方块落在碗外 7 ~ 33 cm。松手之后夹爪开度说明不了什么，只能看。

        容器位置用**放置前**语义地图里的估计（放进东西后容器的连通域会被物体带偏）。头部相机看 `frames` 帧
        （手臂先收拢让开视野），物体位置取两种观测中能拿到的：
        1. 物体被单独检测到：它的地图坐标；
        2. 物体与容器（或贴着容器）并成一个连通域：该连通域里物体颜色的像素（`content_points`，≥ min_pixels 个）
           反投影到世界系的中位数。
        物体位置离容器中心水平距离 ≤ radius_m 为成功，否则 missed_target；两种都没有 → place_unverified
        （unseen_fails = 0 时放行，但 info.verified = False）。
        """
        c = self.place_verify
        if not obj:
            return r
        box_ref = self.locate(container)  # 放置前的估计
        self.manip.stow()  # 手臂让开头部相机视野；收拢失败不影响判断（只是可能被手臂挡住）
        self.object_map.forget(obj)  # 只认放下之后的新观测
        catalog = getattr(self.detector, "catalog", None)
        protos = {p.label: p for p in getattr(catalog, "prototypes", [])}
        found: list[np.ndarray] = []
        for _ in range(int(c.get("frames", 3))):
            obs = self.session.robot.read_observation()
            frame = obs.images["head"]
            max_w = self.perception_cfg.get("max_width_px")
            if max_w:
                from emb_mapping.rgbd_detector import downsample_frame

                frame = downsample_frame(frame, int(max_w))
            T = self.T_world_cam()
            for det in self.detector.detect(frame):
                p = mask_to_map(det, frame, T) if det.mask is not None else None
                if p is None:
                    p = detection_to_map(det, frame, T)
                if p is None:
                    continue
                if box_ref is None and det.label == container:
                    box_ref = p
                if det.label == obj:
                    found.append(np.asarray(p, float))
                    continue
                near = box_ref is not None and float(np.hypot(*(p[:2] - box_ref[:2]))) <= 0.15
                if det.mask is None or not (det.label == container or near):
                    continue
                if obj not in protos or container not in protos:
                    continue
                from emb_mapping.rgbd_detector import content_points

                pts = content_points(frame, det.mask, protos[obj], protos[container], T)
                if pts is not None and len(pts) >= int(c.get("min_pixels", 5)):
                    found.append(np.median(pts, axis=0))
            self.session.clock.sleep_until_s(self.session.clock.now_s() + 0.1)
        info = {**dict(r.info), "verified": False}
        if found and box_ref is not None:
            p_obj = np.median(np.asarray(found), axis=0)
            d = float(np.hypot(*(p_obj[:2] - box_ref[:2])))
            info["place_offset_m"] = round(d, 4)
            self.say(
                f"  放置确认：{obj} 距 {container} 中心 {d * 100:.1f} cm（容许 {c['radius_m'] * 100:.0f} cm）"
            )
            if d > float(c["radius_m"]):
                return SkillResult(SkillStatus.FAILED, "missed_target", r.duration_s, info)
            info["verified"] = True
            return SkillResult(r.status, r.reason, r.duration_s, info)
        missing = container if box_ref is None else obj
        self.say(f"  放置确认：看不清（没看到 {missing}）")
        if c.get("unseen_fails", 1.0):
            return SkillResult(
                SkillStatus.FAILED, f"place_unverified: {missing}_not_seen", r.duration_s, info
            )
        return SkillResult(r.status, r.reason, r.duration_s, info)

    # 手里还拿着东西（上一件事中途失败 / 被叫停）而新任务要空手：先放到柜台上再做（J3 实测：方块没放成，
    # 下一句「把杯子放到碗里」直接 planning_failed）。这一步会播报（say）并记进任务步骤，结果回到手机时看得到。
    HELD_LABEL = {"cube": "方块", "cup": "杯子"}

    def _put_down_first(self, instruction: str, state: Mapping[str, Any]) -> TaskResult | None:
        held = state.get("holding")
        if not held or self.executor is None:
            return None
        from emb_task.catalog import validate_plan

        try:
            validate_plan(
                self.executor._planner.plan(instruction, {"state": dict(state)}),
                self.executor._catalog,
                dict(state),
            )
            return None  # 新任务本来就接着用手里的东西（例如「放到碗里」），不用先放
        except PlanningError as exc:
            if "holding" not in str(exc):
                return None  # 别的原因规划不了：交给正常流程报错
        if str(held) not in self.HELD_LABEL:
            return None
        from emb_core.interfaces import Plan, PlanStep

        # 手里已经拿着，不再走「抓」：直接去柜台放下（柜台台面高、手臂够得着，地点与放置目标在 living_room.yaml）
        fixed = Plan(
            f"先把{self.HELD_LABEL[str(held)]}放到台面上",
            (
                PlanStep("navigate_to", {"target": "counter"}),
                PlanStep("place", {"location": "counter"}),
            ),
        )

        class _Fixed:
            def plan(self, _instruction: str, _context: Mapping[str, Any]) -> Plan:
                return fixed

        _log.info(
            "先放下手里的东西", extra={"fields": {"holding": held, "instruction": instruction}}
        )
        return TaskExecutor(
            self.executor._skills, self.executor._catalog, _Fixed(), max_retries=1
        ).run(fixed.instruction, dict(state))

    def run(self, instruction: str) -> TaskResult:
        if self.executor is None:
            raise ConfigError("没有配置任务执行器")
        state = {"holding": next((h for h in self.manip.holding.values() if h), None)}
        self.say(f"指令：{instruction}")
        first = self._put_down_first(instruction, state)
        if first is not None:
            self.say(f"  先放下手里的东西：{'完成' if first.success else '失败'}（{first.reason}）")
            if not first.success:
                first.reason = f"put_down_first_failed: {first.reason}"
                return first
            state = {"holding": next((h for h in self.manip.holding.values() if h), None)}
        res = self.executor.run(instruction, state)
        if first is not None:
            res.steps[:0] = first.steps  # 不算进 plans：那是重规划次数的口径
        for p in res.plans:
            self.say(
                "  计划："
                + " → ".join(
                    f"{s.skill}({', '.join(f'{v}' for v in s.args.values())})" for s in p.steps
                )
            )
        self.say(
            f"  结果：{'完成' if res.success else '失败'}（{res.reason}），用时 {res.duration_s:.1f} s（墙钟）"
        )
        return res


class _FnSkill:
    def __init__(self, name: str, fn: Any, key: str) -> None:
        self.name = name
        self._fn = fn
        self._key = key

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        return self._fn(str(args[self._key])) if self._key else self._fn()


def _arm_models(session: Any, plat: Any) -> dict[str, ArmModel]:
    models = {}
    for arm, chain_safety in session.safety.items():
        limits = getattr(chain_safety, "joint_limits", None)
        lo = np.array([-2.0, -1.8, -1.6, -1.8, -2.8, 0.0])
        hi = np.array([2.0, 1.8, 1.6, 1.8, 2.8, 1.2])
        if limits is not None:
            lo, hi = np.asarray(limits[0], float), np.asarray(limits[1], float)
        models[arm] = ArmModel(plat.chain, plat.gripper, lo, hi, STOW_RAD.copy())
    return models


def build_agent(
    session: Any, nav_cfg: Mapping[str, Any], config_root: Path, platform: Any = None
) -> HumanoidAgent:
    """按导航配置组装整机智能体。仿真（MuJoCo 场景）与真机只在 `platform` 不同（ADR-0022）。"""
    from emb_apps.platform import make_platform

    base = session.robot.base
    if base is None:
        raise ConfigError("轮式人形智能体需要底盘（robot.base）")
    plat = platform or make_platform(session, nav_cfg, config_root)
    scene = plat.scene
    grid = plat.grid

    # 地图与规划
    export = nav_cfg["map"].get("export")
    if export:
        out = Path(export)
        out.parent.mkdir(parents=True, exist_ok=True)
        grid.save_pgm(out)
    pcfg = PlannerConfig(**dict(nav_cfg.get("planner", {})))
    lcfg = dict(nav_cfg.get("lidar", {}))
    planner = ScanAwarePlanner(grid, pcfg, max_range_m=float(lcfg.get("max_range_m", 6.0)) / 2)
    lidar = plat.lidar

    # 定位（ADR-0021）：odom = 纯里程计（对照组）；scan = 里程计 + 激光地图匹配校正（默认）
    loc_cfg = dict(nav_cfg.get("localization", {}))
    loc_mode = str(loc_cfg.pop("mode", "scan"))
    loc_cfg.pop("output", None)  # 融合定位输出模式（迭代 v6），由 emb_apps.assembly 读取

    def odom() -> Pose2D:
        return base.read_state().pose

    localizer = None
    if loc_mode == "scan":
        from emb_mapping.scan_localizer import ScanLocalizerConfig, ScanMatchLocalizer

        localizer = ScanMatchLocalizer(
            grid, odom, lidar.read, session.clock.now_s, ScanLocalizerConfig(**loc_cfg)
        )

        def pose() -> Pose2D:
            return localizer.pose2d()
    elif loc_mode == "odom":
        pose = odom
    else:
        raise ConfigError(f"localization.mode 应为 scan 或 odom，实际 {loc_mode!r}")

    places = {
        k: Pose2D(float(v["x_m"]), float(v["y_m"]), float(v.get("yaw_rad", 0.0)))
        for k, v in nav_cfg["places"].items()
    }
    dist_field = grid.distance_field_m()

    def static_distance(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        ix = np.floor((xs - grid.origin_xy_m[0]) / grid.resolution_m).astype(np.int64)
        iy = np.floor((ys - grid.origin_xy_m[1]) / grid.resolution_m).astype(np.int64)
        h, w = grid.shape
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        out = np.zeros(xs.shape)
        out[ok] = dist_field[iy[ok], ix[ok]]
        return out

    navigator = Navigator(
        base,
        planner,
        pose,
        session.clock,
        PathFollower(FollowerConfig(**dict(nav_cfg.get("follower", {})))),
        lidar.read,
        NavConfig(**dict(nav_cfg.get("nav", {}))),
        static_distance=static_distance,
    )
    nav_skill = NavigateSkill(navigator, places)

    # 本体坐标系：估计位姿 × 外参（仿真：模型中读一次；真机：标定文件）
    frames = RobotFrames(plat.extrinsics, pose)
    cam_frame = plat.camera_frame

    # 感知与语义地图：pixel = 纯像素 RGB-D 检测（ADR-0021，默认，真机可用）；gt = 仿真分割替身（仅仿真对照组）
    per = dict(nav_cfg.get("perception", {}))
    cam = session.robot.cameras["head"]
    gt_detector = None
    if plat.is_sim:
        from emb_hal.mujoco import MujocoObjectDetector

        gt_detector = MujocoObjectDetector(scene, cam_frame, cam._w, cam._h, per.get("labels"))
    mode = str(per.get("mode", "pixel"))
    if mode == "gt":
        if gt_detector is None:
            raise ConfigError("perception.mode = gt 只能在仿真中使用")
        detector: Any = gt_detector
    elif mode == "pixel":
        from emb_mapping.rgbd_detector import DetectorConfig, ObjectCatalog, RgbdObjectDetector

        cat_path = config_root / "perception" / f"{per.get('catalog', 'living_room_objects')}.yaml"
        if not cat_path.is_file():
            raise ConfigError(
                f"像素检测需要物体原型库 {cat_path}，先运行 tools/register_objects.py"
            )
        catalog = ObjectCatalog.from_dict(load_yaml(cat_path))
        detector = RgbdObjectDetector(
            catalog,
            lambda: Transform.from_matrix(frames.T_map(cam_frame)),
            DetectorConfig(**dict(per.get("detector", {}))),
        )
    else:
        raise ConfigError(f"perception.mode 应为 pixel 或 gt，实际 {mode!r}")
    omap = ObjectMap(
        association_radius_m=float(per.get("association_radius_m", 0.12)),
        min_score=float(per.get("min_score", 0.3)),
    )

    # 操作
    arms = _arm_models(session, plat)

    def locate_from_map(label: str) -> np.ndarray | None:
        found = omap.query(label)
        return None if not found else np.asarray(found[0].position_m, dtype=np.float64)

    place_targets: dict[str, Any] = {}
    for name, spec in dict(nav_cfg.get("place_targets", {})).items():
        if "object" in spec:
            obj, dz = str(spec["object"]), float(spec.get("height_m", 0.0))

            def _t(obj: str = obj, dz: float = dz) -> np.ndarray | None:
                p = locate_from_map(obj)
                return None if p is None else p + np.array([0.0, 0.0, dz])

            place_targets[name] = _t
        else:
            xyz = np.asarray(spec["xyz_m"], dtype=np.float64)
            place_targets[name] = lambda xyz=xyz: xyz.copy()

    grip_min = float(dict(nav_cfg.get("grasp", {})).get("min_opening_rad", 0.15))

    def holding_check(arm: str, label: str) -> bool:
        """抓取判定（本体感觉，真机同样可用）：闭合指令下夹爪仍张开 ≥ min_opening_rad 说明手指被物体挡住。"""
        q = np.asarray(session.robot.arms[arm].read_state().position_rad)
        return bool(
            q[
                arms[arm].gripper.index_in(
                    list(arms[arm].chain.joint_names) + [arms[arm].gripper.joint]
                )
            ]
            > grip_min
        )

    manip = ManipulationSkills(
        session.robot,
        session.safety,
        session.clock,
        session.loop,
        arms,
        frames.T_map,
        locate_from_map,
        place_targets,
        holding_check,
        ManipConfig(),
        on_grasp=omap.forget,
    )
    from emb_skills.skills import BaseMoveSkill

    base_move = BaseMoveSkill(
        session.robot,
        session.clock,
        control_hz=20.0,
        timeout_s=10.0,
        max_linear_m_s=0.15,
        max_angular_rad_s=0.5,
        tolerance_m=0.01,
        tolerance_rad=0.02,
    )
    agent = HumanoidAgent(
        session,
        navigator,
        nav_skill,
        manip,
        omap,
        detector,
        planner,
        places,
        perception_cfg=per,
        base_move=base_move,
        gt_detector=gt_detector,
        frames=frames,
        localizer=localizer,
    )
    agent.platform = plat
    agent.dock_cfg.update({k: float(v) for k, v in dict(nav_cfg.get("dock", {})).items()})
    agent.place_containers = {
        str(k): str(v["object"])
        for k, v in dict(nav_cfg.get("place_targets", {})).items()
        if "object" in v
    }
    agent.place_verify.update(
        {k: float(v) for k, v in dict(nav_cfg.get("place_verify", {})).items()}
    )
    if gt_detector is not None:
        # 会话关闭时释放检测器的离屏渲染上下文（先于相机与模型释放，避免 EGL 析构顺序报错）
        session.extras.setdefault("closers", []).append(gt_detector.close)

    # 电池：优先用机器人配置里的电池设备（真机 BMS / 仿真电池设备）；旧配置兼容：按导航配置创建仿真电池
    agent.battery = (
        plat.battery.sim_battery if hasattr(plat.battery, "sim_battery") else plat.battery
    )
    bat_cfg = dict(nav_cfg.get("battery", {}))
    if agent.battery is None and bat_cfg and plat.is_sim:
        from emb_hal.mujoco import SimBattery

        dock_xy = bat_cfg.pop("dock_xy_m", None)
        from emb_core.devices import unwrap

        agent.battery = SimBattery(scene.sim, unwrap(base), dock_xy_m=dock_xy, **bat_cfg)
        if hasattr(base, "_battery"):
            base._battery = agent.battery.voltage

    # 行人（仅仿真）
    if plat.is_sim:
        from emb_core.devices import unwrap
        from emb_hal.mujoco import PedestrianDriver

        raw_base = unwrap(base)
        for name, pcfg in dict(nav_cfg.get("pedestrians", {})).items():
            drv = PedestrianDriver(scene.sim, name)
            if bool(dict(pcfg or {}).get("yields", True)):
                drv.watch(
                    lambda: raw_base._true_xyyaw()[:2],
                    float(dict(pcfg or {}).get("stop_distance_m", 0.7)),
                )
            agent.pedestrians[name] = drv

    # 任务层
    from emb_task.hybrid_planner import catalog_for_places

    # navigate_to 的地点 = 这份导航配置里真有的地点（R2：全屋实验多了走廊、书房、主卧……）
    catalog = catalog_for_places(
        SkillCatalog.load(config_root / "task" / "humanoid_skills.yaml"), list(agent.places)
    )
    task_planner: Any
    if (config_root / "task" / "humanoid_policy.yaml").is_file():
        # R1：停下 / 安全拒绝 / 追问 → 房间名（R2）→ 规则 → 大模型（有 hearthd 令牌时）→ 做不了
        from emb_task.hybrid_planner import load_hybrid_planner

        task_planner = load_hybrid_planner(config_root / "task", nav=nav_cfg)
        _log.info(
            "任务规划器", extra={"fields": {"type": "hybrid", "llm": task_planner._llm is not None}}
        )
    else:
        rules = load_yaml(config_root / "task" / "humanoid_rules.yaml")
        task_planner = RuleBasedPlanner(rules["rules"], rules.get("aliases"), rules.get("derived"))
    skills = {
        "navigate_to": _FnSkill("navigate_to", agent.navigate, "target"),
        "pick": _FnSkill("pick", agent.pick, "object"),
        "place": _FnSkill("place", agent.place, "location"),
        "go_home": _FnSkill("go_home", lambda: agent.navigate("home"), ""),
    }
    agent.executor = TaskExecutor(skills, catalog, task_planner, max_retries=1)  # type: ignore[arg-type]
    return agent
