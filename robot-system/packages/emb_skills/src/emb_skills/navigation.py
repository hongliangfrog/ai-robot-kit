"""自主导航（ADR-0020）：全局 A* 规划 + 纯追踪路径跟踪 + 激光近距离防撞 + 重规划 + 终点位姿对准。

分工与 Nav2 一致（本模块是它的最小可用实现，接口按 Nav2 的 NavigateToPose 语义设计，以后可替换）：

- 全局规划：`emb_mapping.planning.GridPlanner`（膨胀栅格 A*）；
- 局部控制：`PathFollower`，全向底盘的纯追踪——沿路径前视 `lookahead_m` 取目标点，平移速度指向目标点，
  接近终点按距离减速；偏航独立控制（行进中朝向行进方向，最后对准目标偏航）；
- 安全：速度指令全部经过 `SafeBase`（底盘安全过滤，组装时强制接入）；激光雷达前方扇区在
  `stop_distance_m` 内有障碍即停车等待，持续 `blocked_replan_s` 后把扫描结果写进地图并重规划；
- 定位：`Localizer`（地图坐标系位姿）；仿真中是里程计或真值，真机上接 SLAM。

`NavigateSkill.execute({"target": 名称})` 或 `{"x_m", "y_m", "yaw_rad"}`；命名地点来自导航配置。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.clock import Clock, RateTimer
from emb_core.errors import ConfigError, PlanningError
from emb_core.interfaces import Base, SkillResult, SkillStatus
from emb_core.log import get_logger
from emb_core.types import BaseVelocity, Pose2D, wrap_angle_rad

_log = get_logger(__name__)

PoseSource = Callable[[], Pose2D]
ScanSource = Callable[[], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class FollowerConfig:
    lookahead_m: float = 0.35
    max_linear_m_s: float = 0.4
    max_angular_rad_s: float = 1.2
    k_yaw: float = 2.0
    goal_tolerance_m: float = 0.04
    yaw_tolerance_rad: float = 0.05
    slow_radius_m: float = 0.5
    min_linear_m_s: float = 0.05
    face_travel: bool = True  # 行进中朝向行进方向（相机看前方），最后再对准目标偏航
    face_travel_min_m: float = 0.4  # 剩余距离小于它时不再转向行进方向，直接转到目标偏航
    # 精化 R1：位置进入容差后锁存，之后只原地转向（防止"到了又走、走了又转"的振荡）；
    # 位置误差超过 xy_release_m（默认 2 倍容差）才解锁
    stateful_goal: bool = True
    xy_release_m: float | None = None


@dataclass
class _Progress:
    seg: int = 0


class PathFollower:
    """全向底盘纯追踪控制器（无状态除当前线段索引）。"""

    def __init__(self, config: FollowerConfig | None = None) -> None:
        self.config = config or FollowerConfig()
        self._path: list[tuple[float, float]] = []
        self._goal_yaw = 0.0
        self._prog = _Progress()
        self.xy_latched = False

    def set_path(self, waypoints: Sequence[tuple[float, float]], goal_yaw_rad: float) -> None:
        if len(waypoints) < 1:
            raise PlanningError("路径为空")
        new_goal = tuple(map(float, waypoints[-1]))
        same_goal = (
            bool(self._path)
            and math.hypot(new_goal[0] - self._path[-1][0], new_goal[1] - self._path[-1][1]) < 1e-6
        )
        self._path = [tuple(map(float, p)) for p in waypoints]  # type: ignore[misc]
        if len(self._path) == 1:
            self._path = [self._path[0], self._path[0]]
        if not (same_goal and abs(wrap_angle_rad(float(goal_yaw_rad) - self._goal_yaw)) < 1e-6):
            self.xy_latched = False  # 换目标才清锁存（同一目标的重规划保留）
        self._goal_yaw = float(goal_yaw_rad)
        self._prog = _Progress()

    def _rotate_only(self, pose: Pose2D, stamp_s: float) -> tuple[BaseVelocity, bool]:
        c = self.config
        err = wrap_angle_rad(self._goal_yaw - pose.yaw_rad)
        if abs(err) < c.yaw_tolerance_rad:
            return BaseVelocity(stamp_s=stamp_s), True
        wz = max(-c.max_angular_rad_s, min(c.max_angular_rad_s, c.k_yaw * err))
        # 小角度时保证最小角速度（克服静摩擦），但不超过 k·err 的两倍，避免过冲
        min_w = min(0.15, 2 * c.k_yaw * abs(err))
        if abs(wz) < min_w:
            wz = math.copysign(min_w, err)
        return BaseVelocity(0.0, 0.0, wz, stamp_s), False

    @property
    def goal_xy(self) -> tuple[float, float]:
        return self._path[-1]

    @property
    def path(self) -> list[tuple[float, float]]:
        """当前路径中尚未走过的部分（从当前线段起点开始）。"""
        return list(self._path[self._prog.seg :])

    def remaining_m(self, pose: Pose2D) -> float:
        i = self._prog.seg
        pts = [(pose.x_m, pose.y_m), *self._path[i + 1 :]]
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))

    def _lookahead(self, pose: Pose2D) -> tuple[float, float]:
        L = self.config.lookahead_m
        px, py = pose.x_m, pose.y_m
        # 推进线段索引：投影越过当前线段终点就前进
        while self._prog.seg < len(self._path) - 2:
            ax, ay = self._path[self._prog.seg]
            bx, by = self._path[self._prog.seg + 1]
            dx, dy = bx - ax, by - ay
            seg2 = dx * dx + dy * dy
            t = ((px - ax) * dx + (py - ay) * dy) / seg2 if seg2 > 0 else 1.0
            if t >= 1.0 or math.hypot(bx - px, by - py) < L * 0.5:
                self._prog.seg += 1
            else:
                break
        # 从投影点沿路径前进 L
        i = self._prog.seg
        ax, ay = self._path[i]
        bx, by = self._path[i + 1]
        dx, dy = bx - ax, by - ay
        seg = math.hypot(dx, dy)
        t = 0.0 if seg == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (seg * seg)))
        remain = L
        cx, cy = ax + t * dx, ay + t * dy
        j = i
        while True:
            nx, ny = self._path[j + 1]
            d = math.hypot(nx - cx, ny - cy)
            if d >= remain or j + 2 >= len(self._path):
                if d >= remain and d > 0:
                    return cx + (nx - cx) * remain / d, cy + (ny - cy) * remain / d
                return nx, ny
            remain -= d
            cx, cy = nx, ny
            j += 1

    def command(self, pose: Pose2D, stamp_s: float) -> tuple[BaseVelocity, bool]:
        """返回（机体系速度指令，是否到达）。"""
        c = self.config
        gx, gy = self._path[-1]
        dist_goal = math.hypot(gx - pose.x_m, gy - pose.y_m)
        yaw_err_goal = wrap_angle_rad(self._goal_yaw - pose.yaw_rad)
        if c.stateful_goal:
            release = c.xy_release_m if c.xy_release_m is not None else 2.0 * c.goal_tolerance_m
            if self.xy_latched and dist_goal > release:
                self.xy_latched = False
            if not self.xy_latched and dist_goal < c.goal_tolerance_m:
                self.xy_latched = True
            if self.xy_latched:
                return self._rotate_only(pose, stamp_s)
        if dist_goal < c.goal_tolerance_m and abs(yaw_err_goal) < c.yaw_tolerance_rad:
            return BaseVelocity(stamp_s=stamp_s), True
        tx, ty = self._lookahead(pose)
        ex, ey = tx - pose.x_m, ty - pose.y_m
        n = math.hypot(ex, ey)
        remaining = self.remaining_m(pose)
        speed = c.max_linear_m_s * min(1.0, remaining / max(c.slow_radius_m, 1e-6))
        if dist_goal >= c.goal_tolerance_m:
            speed = max(speed, c.min_linear_m_s)
        else:
            speed = 0.0
        # 终点附近的精确停靠：直接比例控制到终点
        if remaining < c.lookahead_m:
            ex, ey = gx - pose.x_m, gy - pose.y_m
            n = math.hypot(ex, ey)
            speed = min(speed, 1.5 * n) if n >= c.goal_tolerance_m else 0.0
        vx_w, vy_w = (ex / n * speed, ey / n * speed) if n > 1e-9 else (0.0, 0.0)
        # 期望偏航：行进中朝向行进方向，终点附近对准目标偏航
        if c.face_travel and remaining > c.face_travel_min_m and n > 1e-6:
            yaw_ref = math.atan2(ey, ex)
        else:
            yaw_ref = self._goal_yaw
        yaw_err = wrap_angle_rad(yaw_ref - pose.yaw_rad)
        wz = max(-c.max_angular_rad_s, min(c.max_angular_rad_s, c.k_yaw * yaw_err))
        # 偏航误差大时先减速转向（避免侧着撞门框），全向底盘仍可侧移
        if abs(yaw_err) > 0.8 and c.face_travel and remaining > c.face_travel_min_m:
            vx_w, vy_w = 0.3 * vx_w, 0.3 * vy_w
        cy_, sy_ = math.cos(pose.yaw_rad), math.sin(pose.yaw_rad)
        vx_b = cy_ * vx_w + sy_ * vy_w
        vy_b = -sy_ * vx_w + cy_ * vy_w
        return BaseVelocity(vx_b, vy_b, wz, stamp_s), False


@dataclass(frozen=True)
class NavConfig:
    control_hz: float = 20.0
    timeout_s: float = 60.0
    stop_distance_m: float = 0.30  # 行进方向扇区内障碍小于该距离即停车（机器人边缘到障碍）
    robot_radius_m: float = 0.27  # 激光测距从底盘中心算起，减去半径才是离边缘的距离
    sector_half_rad: float = 0.6
    blocked_replan_s: float = 1.5
    max_replans: int = 5
    # 动态障碍（ADR-0021）：前方扇区内障碍在 slow_distance_m 内按距离线性降速；太近（< stop）停车等待；
    # 障碍在 retreat_distance_m 内还在逼近 → 后退让行；等待 wait_s 仍未让开再把扫描写进地图重规划
    slow_distance_m: float = 0.8
    retreat_distance_m: float = (
        0.12  # 任意方向障碍离边缘小于它 → 朝最空的方向退让（人向机器人走来）
    )
    retreat_speed_m_s: float = 0.12
    wait_s: float = 4.0
    progress_m: float = 0.15
    lost_timeout_s: float = 5.0  # 加固 H2：定位丢失时停车等待，超过它失败
    # ADR-0030：离终点已经不到这个距离、却因安全降速 / 停车框贴着家具挪不动（wait_s 内没有进展）时按到达处理，
    # 剩下的几厘米交给停靠微调（按激光净空的短距离相对移动）。0 = 关闭（仿真默认）；真机操作类地点贴着台面时需要
    near_goal_accept_m: float = 0.0


@dataclass
class NavResult:
    status: SkillStatus
    reason: str
    duration_s: float
    path_length_m: float = 0.0
    traveled_m: float = 0.0
    replans: int = 0
    waits: int = 0  # 因前方障碍停车等待的次数
    yields: int = 0  # 后退让行的次数
    final_error_m: float = float("nan")
    final_yaw_error_rad: float = float("nan")
    trace: list[tuple[float, float, float]] = field(default_factory=list)
    recoveries: list[str] = field(default_factory=list)  # 执行过的恢复行为（产业级清单 1.5）


class Navigator:
    """规划 → 跟踪 → 防撞 → 重规划的执行器。"""

    def __init__(
        self,
        base: Base,
        planner: Any,
        pose_source: PoseSource,
        clock: Clock,
        follower: PathFollower | None = None,
        scan_source: ScanSource | None = None,
        config: NavConfig | None = None,
        static_distance: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.base = base
        self.planner = planner
        self.pose = pose_source
        self.clock = clock
        self.follower = follower or PathFollower()
        self.scan = scan_source
        self.config = config or NavConfig()
        # 每个控制周期的回调 (pose, now)：遥测记录定位轨迹用
        self.on_tick: Callable[[Pose2D, float], None] | None = None
        # 静态地图的距离场查询 (xs, ys) -> 到最近静态障碍的距离；用于区分"地图里有的家具"和"动态障碍（人）"
        self.static_distance = static_distance
        # 能力盘点 2026-09-29：额外的速度调节与障碍源（都可选，None = 旧行为）
        # speed_hooks：每个控制周期调用 (pose, now) -> (倍率 0~1, 原因)；取最小值。人群、地面风险、安全监督降速
        self.speed_hooks: list[Callable[[Pose2D, float], tuple[float, str]]] = []
        # obstacle_hooks：重规划时调用 (pose) -> (angles, ranges) 虚拟激光（人的预测轨迹、台阶口），叠进临时层
        self.obstacle_hooks: list[Callable[[Pose2D], tuple[np.ndarray, np.ndarray]]] = []
        self.last_speed_reason = ""
        # 产业级清单 1.5（可选，None = 旧行为）：
        # path_hook：规划出的折线 → 平滑后的路点（emb_mapping.path_smoothing.smooth + resample）
        self.path_hook: Callable[[list[tuple[float, float]]], list[tuple[float, float]]] | None = (
            None
        )
        # recovery：emb_skills.nav_recovery.RecoveryPolicy；每次 go_to 开始时 reset
        self.recovery: Any = None
        # local_planner：(pose, 上一周期速度, 当前路径, now) -> (vx, vy, wz) | None（DWA；None = 用纯追踪的指令）
        self.local_planner: (
            Callable[
                [Pose2D, tuple[float, float, float], list[tuple[float, float]], float],
                tuple[float, float, float] | None,
            ]
            | None
        ) = None
        self._last_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
        # 控制导航待办 E2（都可选，None / 空 = 旧行为）：
        # global_planner：(start_xy, goal_xy, goal_yaw) -> PlannedPath（Hybrid A* / 路网）；失败回退 self.planner
        self.global_planner: (
            Callable[[tuple[float, float], tuple[float, float], float], Any] | None
        ) = None
        # path_check：(pose, 剩余路径, now) -> 是否被挡（路径有效性检查；True → 提前重规划）
        self.path_check: Callable[[Pose2D, list[tuple[float, float]], float], bool] | None = None
        # cmd_filters：最终指令的后处理链（速度平滑器、碰撞监控）；(cmd, pose, now) -> cmd；可带 reset()
        self.cmd_filters: list[Callable[[BaseVelocity, Pose2D, float], BaseVelocity]] = []
        # 加固 H1：取消令牌（有 .cancelled / .reason；服务为每个任务设置）；None = 不可取消（旧行为）
        self.cancel_token: Any = None
        # 加固 H2：定位质量 () -> bool（False = 定位丢失，停车等待）；None = 不检查
        self.localization_ok: Callable[[], bool] | None = None

    def _plan(self, start_xy: tuple[float, float], goal: Pose2D) -> Any:
        if self.global_planner is not None:
            try:
                return self.global_planner(start_xy, (goal.x_m, goal.y_m), goal.yaw_rad)
            except Exception as exc:
                _log.info("全局规划插件失败，回退栅格 A*", extra={"fields": {"error": str(exc)}})
        return self.planner.plan(start_xy, (goal.x_m, goal.y_m))

    def _filter(self, cmd: BaseVelocity, pose: Pose2D, now: float) -> BaseVelocity:
        for f in self.cmd_filters:
            try:
                cmd = f(cmd, pose, now)
            except Exception as exc:  # 滤波器出错：保守停车
                _log.warning("指令滤波失败，停车", extra={"fields": {"error": str(exc)}})
                self._reset_filters()
                return BaseVelocity(0.0, 0.0, 0.0, now)
        return cmd

    def _stop_cmd(self, now: float) -> None:
        """零速指令：停车本身不经过滤波（平滑器会把"立即停"变成斜坡）；平滑器状态同步清零。"""
        self._last_cmd = (0.0, 0.0, 0.0)
        self._reset_filters()
        self.base.send_velocity(BaseVelocity(0.0, 0.0, 0.0, now))

    def _reset_filters(self) -> None:
        for f in self.cmd_filters:
            r = getattr(f, "reset", None)
            if callable(r):
                try:
                    r()
                except Exception:
                    pass

    def _clearance(self, heading: float, half: float | None = None) -> float:
        """机体系 `heading` 方向扇区内，最近障碍离机器人边缘的距离（没有激光时为 inf）。"""
        if self.scan is None:
            return math.inf
        angles, ranges = self.scan()
        rel = np.abs((angles - heading + math.pi) % (2 * math.pi) - math.pi)
        sector = ranges[rel <= (self.config.sector_half_rad if half is None else half)]
        if sector.size == 0:
            return math.inf
        return float(np.nanmin(sector)) - self.config.robot_radius_m

    def _blocked(self, cmd: BaseVelocity, remaining_m: float) -> bool:
        """行进方向扇区内的障碍离机器人边缘小于 `stop_distance_m`，且挡在剩余路程之内。

        比剩余路程更远的障碍不算阻挡：停靠点本来就贴着台面（规划器已在膨胀地图上验证过可达）。
        """
        v = math.hypot(cmd.vx_m_s, cmd.vy_m_s)
        if v < 1e-3:
            return False
        edge = self._clearance(math.atan2(cmd.vy_m_s, cmd.vx_m_s))
        return edge < self.config.stop_distance_m and edge < remaining_m - 0.02

    def _escape_direction(self) -> float | None:
        """全向检查：最近障碍离边缘 < retreat_distance_m 时，返回背离它、且净空最大的机体系方向；否则 None。

        静止的家具不会触发（停靠点离台面的净空由规划保证 ≥ 膨胀余量 > retreat_distance_m）。
        """
        c = self.config
        if self.scan is None:
            return None
        angles, ranges = self.scan()
        edge = ranges - c.robot_radius_m
        if self.static_distance is not None:
            # 只对动态障碍退让：激光端点离静态地图障碍 > 0.12 m 的才算（家具不触发退让）
            p = self.pose()
            ok = np.isfinite(ranges)
            ex = p.x_m + np.where(ok, ranges, 0.0) * np.cos(angles + p.yaw_rad)
            ey = p.y_m + np.where(ok, ranges, 0.0) * np.sin(angles + p.yaw_rad)
            dynamic = ok & (self.static_distance(ex, ey) > 0.12)
            edge = np.where(dynamic, edge, np.inf)
        k = int(np.argmin(edge))
        if not np.isfinite(edge[k]) or edge[k] >= c.retreat_distance_m:
            return None
        threat = float(angles[k])
        best, best_room = None, -math.inf
        for dth in np.linspace(math.pi / 2, 3 * math.pi / 2, 9):  # 背离威胁的半圆
            d = threat + dth
            room = self._clearance(d, 0.35)
            if room > best_room:
                best, best_room = d, room
        return best if best_room > c.retreat_distance_m else None

    def _hook_scale(self, pose: Pose2D, now: float) -> float:
        s, why = 1.0, ""
        for h in self.speed_hooks:
            try:
                k, r = h(pose, now)
            except Exception as exc:  # 调节器出错：保守处理（停车），不让异常打断导航循环
                k, r = 0.0, f"speed_hook_error: {exc}"
            if k < s:
                s, why = float(k), r
        self.last_speed_reason = why
        return max(0.0, min(1.0, s))

    def _add_hook_obstacles(self, pose: Pose2D) -> None:
        if not self.obstacle_hooks or not hasattr(self.planner, "add_scan"):
            return
        angles_all, ranges_all = [], []
        for h in self.obstacle_hooks:
            try:
                a, r = h(pose)
            except Exception:
                continue
            angles_all.append(np.asarray(a, float))
            ranges_all.append(np.asarray(r, float))
        if self.scan is not None:
            a, r = self.scan()
            angles_all.append(np.asarray(a, float))
            ranges_all.append(
                np.where(
                    np.asarray(r) < self.config.robot_radius_m + self.config.slow_distance_m + 0.5,
                    r,
                    np.inf,
                )
            )
        if angles_all:
            self.planner.add_scan(
                (pose.x_m, pose.y_m, pose.yaw_rad),
                np.concatenate(angles_all),
                np.concatenate(ranges_all),
            )

    def _regulate(self, cmd: BaseVelocity, remaining_m: float, scale: float = 1.0) -> BaseVelocity:
        """按行进方向净空线性降速（Nav2 RPP 的"接近障碍降速"），再乘外部调节倍率。"""
        c = self.config
        if scale < 1.0:
            cmd = BaseVelocity(
                cmd.vx_m_s * scale,
                cmd.vy_m_s * scale,
                cmd.wz_rad_s * max(scale, 0.3) if scale > 0 else 0.0,
                cmd.stamp_s,
            )
        v = math.hypot(cmd.vx_m_s, cmd.vy_m_s)
        if v < 1e-3:
            return cmd
        edge = self._clearance(math.atan2(cmd.vy_m_s, cmd.vx_m_s))
        if edge >= c.slow_distance_m or edge >= remaining_m:
            return cmd
        k = max(0.25, (edge - c.stop_distance_m) / max(c.slow_distance_m - c.stop_distance_m, 1e-6))
        return BaseVelocity(cmd.vx_m_s * k, cmd.vy_m_s * k, cmd.wz_rad_s, cmd.stamp_s)

    def _waypoints(self, path: Any) -> list[tuple[float, float]]:
        wps = [tuple(p) for p in path.waypoints_xy_m]
        if self.path_hook is None or len(wps) < 3:
            return wps
        try:
            return [(float(x), float(y)) for x, y in self.path_hook(wps)]
        except Exception as exc:  # 平滑失败不影响导航：用原折线
            _log.warning("路径平滑失败，用原路径", extra={"fields": {"error": str(exc)}})
            return wps

    def _recover(self, pose: Pose2D, goal: Pose2D, res: NavResult) -> bool:
        def replan_ok() -> bool:
            p = self.pose()
            try:
                path = self._plan((p.x_m, p.y_m), goal)
            except PlanningError:
                return False
            self.follower.set_path(self._waypoints(path), goal.yaw_rad)
            return True

        ok, log = self.recovery.recover(replan_ok)
        res.recoveries = [n for n, _ in log]
        _log.info("导航恢复", extra={"fields": {"ok": ok, "steps": res.recoveries}})
        return bool(ok)

    def go_to(self, goal: Pose2D) -> NavResult:
        c = self.config
        t0 = self.clock.now_s()
        start = self.pose()
        if self.recovery is not None:
            self.recovery.reset()
        self._reset_filters()
        lp_reset = getattr(self.local_planner, "reset", None)
        if callable(lp_reset):  # MPPI 的热启动序列不跨目标沿用
            lp_reset()
        try:
            path = self._plan((start.x_m, start.y_m), goal)
        except PlanningError as exc:
            return NavResult(SkillStatus.FAILED, f"no_path: {exc}", 0.0)
        self.follower.set_path(self._waypoints(path), goal.yaw_rad)
        res = NavResult(SkillStatus.FAILED, "timeout", 0.0, path_length_m=path.length_m)
        timer = RateTimer(self.clock, c.control_hz)
        blocked_since: float | None = None
        last = start
        # 进度看门狗：剩余路程在 wait_s 内没有减少 progress_m → 视为被挡死（包括和礼让的人互相等待）
        best_remaining = math.inf
        last_progress_s = t0
        lost_since: float | None = None
        try:
            while self.clock.now_s() - t0 < c.timeout_s:
                now = self.clock.now_s()
                # 加固 H1：导航中途取消（操作员取消 / 服务故障）
                tok = self.cancel_token
                if tok is not None and getattr(tok, "cancelled", False):
                    self.base.stop()
                    res.status, res.reason = (
                        SkillStatus.ABORTED,
                        f"cancelled: {getattr(tok, 'reason', '')}",
                    )
                    break
                # 加固 H2：定位丢失 → 停车等待恢复（不按错误的位姿继续开）
                if self.localization_ok is not None:
                    try:
                        loc_ok = bool(self.localization_ok())
                    except Exception:
                        loc_ok = True  # 查询本身出错：不因为监控故障而停机（定位器自己的异常会走别的路径）
                    if not loc_ok:
                        if lost_since is None:
                            lost_since = now
                            _log.warning("定位丢失，停车等待")
                        self._stop_cmd(now)
                        if now - lost_since >= c.lost_timeout_s:
                            res.reason = "localization_lost"
                            break
                        last_progress_s = now  # 等待期间不算"没有进展"
                        timer.sleep()
                        continue
                    lost_since = None
                pose = self.pose()
                res.traveled_m += math.hypot(pose.x_m - last.x_m, pose.y_m - last.y_m)
                last = pose
                res.trace.append((pose.x_m, pose.y_m, pose.yaw_rad))
                if self.on_tick is not None:
                    self.on_tick(pose, now)
                cmd, done = self.follower.command(pose, now)
                if done:
                    self.base.stop()
                    self._last_cmd = (0.0, 0.0, 0.0)
                    res.status, res.reason = SkillStatus.SUCCEEDED, "reached"
                    break
                remaining = self.follower.remaining_m(pose)
                latched = bool(getattr(self.follower, "xy_latched", False))
                if remaining < best_remaining - c.progress_m or latched:
                    # 加固 H4：到达锁存后原地转向本身就是进展，不让看门狗误判为卡住
                    best_remaining, last_progress_s = remaining, now
                stalled = now - last_progress_s >= c.wait_s
                if stalled and 0.0 < remaining < c.near_goal_accept_m:
                    self.base.stop()
                    self._last_cmd = (0.0, 0.0, 0.0)
                    res.status, res.reason = SkillStatus.SUCCEEDED, "reached_near_goal"
                    break
                away = self._escape_direction()
                blocked = self._blocked(cmd, remaining)
                if away is not None or blocked:
                    if away is not None:
                        # 有东西从任意方向逼近到 retreat_distance_m 内（多半是人）：朝净空最大的方向退让
                        res.yields += 1
                        ret = BaseVelocity(
                            c.retreat_speed_m_s * math.cos(away),
                            c.retreat_speed_m_s * math.sin(away),
                            0.0,
                            now,
                        )
                        # 加固 H5：退让指令同样经过碰撞监控 / 平滑器（最后一道防线不能被绕过）
                        if self.cmd_filters:
                            ret = self._filter(ret, pose, now)
                        self._last_cmd = (ret.vx_m_s, ret.vy_m_s, ret.wz_rad_s)
                        self.base.send_velocity(ret)
                    else:
                        self._stop_cmd(now)
                    if blocked_since is None:
                        blocked_since = now
                        res.waits += 1
                    # 先等动态障碍自己让开（wait_s），再把它当作临时障碍重规划绕行
                    if now - blocked_since >= max(c.blocked_replan_s, c.wait_s) or stalled:
                        if res.replans >= c.max_replans:
                            self.base.stop()
                            # 产业级清单 1.5：放弃前先跑恢复行为（清除 / 等待 / 原地转 / 后退），恢复后重规划成功就继续
                            if self.recovery is not None and self._recover(pose, goal, res):
                                blocked_since = None
                                best_remaining, last_progress_s = (
                                    self.follower.remaining_m(self.pose()),
                                    self.clock.now_s(),
                                )
                                continue
                            res.reason = "blocked"
                            break
                        res.replans += 1
                        if self.obstacle_hooks:
                            self._add_hook_obstacles(pose)
                        elif self.scan is not None and hasattr(self.planner, "add_scan"):
                            angles, ranges = self.scan()
                            # 只把近处（阻挡处）的扫描写入临时层；静态地图不变，下次重规划时旧的临时障碍被替换
                            near = np.where(
                                ranges < c.robot_radius_m + c.slow_distance_m + 0.5, ranges, np.inf
                            )
                            self.planner.add_scan((pose.x_m, pose.y_m, pose.yaw_rad), angles, near)
                        try:
                            path = self._plan((pose.x_m, pose.y_m), goal)
                        except PlanningError as exc:
                            self.base.stop()
                            res.reason = f"no_path_after_block: {exc}"
                            break
                        _log.info("导航受阻，重规划", extra={"fields": {"replans": res.replans}})
                        self.follower.set_path(self._waypoints(path), goal.yaw_rad)
                        blocked_since = None
                        best_remaining, last_progress_s = self.follower.remaining_m(pose), now
                elif (
                    stalled
                    and res.replans < c.max_replans
                    and self.scan is not None
                    and hasattr(self.planner, "add_scan")
                ):
                    # 没有被判"阻挡"但长时间没进展（与人互相等待、来回退让）：把近处障碍写入临时层后绕行
                    res.replans += 1
                    if self.obstacle_hooks:
                        self._add_hook_obstacles(pose)
                    else:
                        angles, ranges = self.scan()
                        near = np.where(
                            ranges < c.robot_radius_m + c.slow_distance_m + 0.5, ranges, np.inf
                        )
                        self.planner.add_scan((pose.x_m, pose.y_m, pose.yaw_rad), angles, near)
                    try:
                        path = self._plan((pose.x_m, pose.y_m), goal)
                        self.follower.set_path(self._waypoints(path), goal.yaw_rad)
                    except PlanningError:
                        pass  # 暂时无路：继续等待，下次进度检查再试
                    best_remaining, last_progress_s = self.follower.remaining_m(pose), now
                    blocked_since = None
                else:
                    blocked_since = None
                    if self.path_check is not None and res.replans < c.max_replans and not latched:
                        # 控制导航待办 P4：剩余路径被代价地图里的新障碍挡住 → 不等走到跟前，提前重规划
                        try:
                            invalid = bool(self.path_check(pose, self.follower.path, now))
                        except Exception:
                            invalid = False
                        if invalid:
                            res.replans += 1
                            if self.scan is not None and hasattr(self.planner, "add_scan"):
                                angles, ranges = self.scan()
                                far = (
                                    c.robot_radius_m + c.slow_distance_m + 2.0
                                )  # 只写入前方可信距离内的障碍
                                self.planner.add_scan(
                                    (pose.x_m, pose.y_m, pose.yaw_rad),
                                    angles,
                                    np.where(ranges < far, ranges, np.inf),
                                )
                            try:
                                path = self._plan((pose.x_m, pose.y_m), goal)
                                self.follower.set_path(self._waypoints(path), goal.yaw_rad)
                                cmd, _ = self.follower.command(pose, now)
                                _log.info(
                                    "路径被挡，提前重规划",
                                    extra={"fields": {"replans": res.replans}},
                                )
                            except PlanningError:
                                pass
                    # 加固 H3：终点附近（锁存后 / 剩余路程小于前视距离）由纯追踪的终点控制与原地转向负责，
                    # 局部控制器不管终点朝向，交给它会永远对不准
                    look = float(
                        getattr(getattr(self.follower, "config", None), "lookahead_m", 0.35)
                    )
                    near_goal = latched or remaining < look
                    if self.local_planner is not None and not near_goal:
                        # 产业级清单 1.5：DWA 在代价地图上选速度（避开纯追踪看不到的近处障碍）；无解时退回纯追踪
                        try:
                            lp = self.local_planner(pose, self._last_cmd, self.follower.path, now)
                        except Exception as exc:
                            _log.warning(
                                "局部规划失败，退回纯追踪", extra={"fields": {"error": str(exc)}}
                            )
                            lp = None
                        if lp is not None:
                            cmd = BaseVelocity(lp[0], lp[1], lp[2], now)
                    scale = self._hook_scale(pose, now) if self.speed_hooks else 1.0
                    if scale <= 0.0:
                        # 外部要求停车（人群 / 台阶口）：计入等待；太久没进展由上面的看门狗重规划
                        self._stop_cmd(now)
                    else:
                        out = self._regulate(cmd, remaining, scale)
                        if self.cmd_filters:
                            out = self._filter(out, pose, now)
                        self._last_cmd = (out.vx_m_s, out.vy_m_s, out.wz_rad_s)
                        self.base.send_velocity(out)
                timer.sleep()
        except Exception:
            self.base.stop()
            raise
        else:
            if res.status is not SkillStatus.SUCCEEDED:
                self.base.stop()
        end = self.pose()
        res.duration_s = self.clock.now_s() - t0
        res.final_error_m = math.hypot(goal.x_m - end.x_m, goal.y_m - end.y_m)
        res.final_yaw_error_rad = abs(wrap_angle_rad(goal.yaw_rad - end.yaw_rad))
        return res


class NavigateSkill:
    """技能 `navigate_to`：按名称或坐标导航。"""

    def __init__(
        self, navigator: Navigator, places: Mapping[str, Pose2D], name: str = "navigate_to"
    ) -> None:
        self.name = name
        self.navigator = navigator
        self.places = dict(places)
        self.last_result: NavResult | None = None

    def resolve(self, args: Mapping[str, Any]) -> Pose2D:
        if "target" in args:
            key = str(args["target"])
            if key not in self.places:
                raise ConfigError(f"未知地点 {key!r}，可选 {sorted(self.places)}")
            return self.places[key]
        try:
            return Pose2D(float(args["x_m"]), float(args["y_m"]), float(args.get("yaw_rad", 0.0)))
        except KeyError as exc:
            raise ConfigError("navigate_to 需要 target 或 x_m / y_m") from exc

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        goal = self.resolve(args)
        r = self.navigator.go_to(goal)
        self.last_result = r
        info = {
            "path_length_m": r.path_length_m,
            "traveled_m": r.traveled_m,
            "replans": r.replans,
            "waits": r.waits,
            "yields": r.yields,
            "final_error_m": r.final_error_m,
            "final_yaw_error_rad": r.final_yaw_error_rad,
        }
        return SkillResult(r.status, r.reason, r.duration_s, info)
