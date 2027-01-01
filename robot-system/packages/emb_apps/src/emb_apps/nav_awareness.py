"""导航感知增强（能力盘点 §不具备 5）：把多人跟踪、人群策略、地面风险接到 `Navigator` 的钩子上。

`attach_nav_awareness(agent, cfg)`：
- 人群（`emb_mapping.people`）：每个控制周期用激光更新跟踪；人群等级 → 速度倍率（1 / 0.5 / 0 并语音"借过"）；
  重规划时把人的预测轨迹作为临时障碍（不从人前面抢行）；
- 地面（`emb_mapping.terrain`）：每 `terrain_period_s` 用头部深度相机分析前方地面；台阶口 / 过高门槛 → 停车
  并作为临时障碍重规划；可越过的凸起 → 减速；
- 两者都只**收紧**速度（取最小倍率），不会让机器人比原来更快。

配置（导航配置 `awareness` 段）：`{people: true, terrain: true, terrain_period_s: 0.5, max_step_m: 0.015}`。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from emb_core.errors import PlanningError
from emb_core.types import Pose2D


def attach_nav_awareness(agent: Any, cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    c = dict(cfg or {})
    nav = agent.navigator
    out: dict[str, Any] = {}
    if c.get("people", True) and nav.scan is not None:
        from emb_mapping.people import CrowdPolicy, PeopleConfig, PeopleTracker

        tracker = PeopleTracker(
            PeopleConfig(**dict(c.get("people_config") or {})), nav.static_distance
        )
        policy = CrowdPolicy()

        def crowd_speed(pose: Pose2D, now: float) -> tuple[float, str]:
            angles, ranges = nav.scan()
            tracker.step(now, (pose.x_m, pose.y_m, pose.yaw_rad), angles, ranges)
            k, say = policy.decide(tracker.crowd_level((pose.x_m, pose.y_m)), now)
            if say:
                agent.say(say)
            return k, "crowded" if k < 1.0 else ""

        def people_obstacles(pose: Pose2D) -> tuple[np.ndarray, np.ndarray]:
            return tracker.predicted_obstacles((pose.x_m, pose.y_m, pose.yaw_rad))

        nav.speed_hooks.append(crowd_speed)
        nav.obstacle_hooks.append(people_obstacles)
        out["people"] = tracker
        agent.people_tracker = tracker  # 代价地图社交层读取

    cam = None
    try:
        cam = agent.session.robot.cameras.get("head")
    except Exception:
        cam = None
    if c.get("terrain", True) and cam is not None and agent.frames is not None:
        from emb_mapping.terrain import TerrainConfig, analyze, as_scan

        tcfg = TerrainConfig(max_step_m=float(c.get("max_step_m", 0.015)))
        period = float(c.get("terrain_period_s", 0.5))
        state: dict[str, Any] = {"t": -1e9, "report": None}

        def terrain_speed(pose: Pose2D, now: float) -> tuple[float, str]:
            if now - state["t"] >= period:
                state["t"] = now
                try:
                    frame = cam.read()
                    state["report"] = analyze(
                        frame, agent.T_world_cam(), (pose.x_m, pose.y_m), tcfg
                    )
                except Exception:
                    state["report"] = None
            rep = state["report"]
            if rep is None:
                return 1.0, ""
            return rep.speed_scale, "terrain: 台阶 / 门槛" if rep.speed_scale < 1.0 else ""

        def terrain_obstacles(pose: Pose2D) -> tuple[np.ndarray, np.ndarray]:
            rep = state["report"]
            if rep is None or not rep.blocked:
                return np.zeros(0), np.zeros(0)
            return as_scan(rep, (pose.x_m, pose.y_m, pose.yaw_rad))

        nav.speed_hooks.append(terrain_speed)
        nav.obstacle_hooks.append(terrain_obstacles)
        out["terrain"] = state
    return out


def attach_nav_quality(agent: Any, cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """产业级清单 1.5 接入导航主链路（配置 `nav_quality` 段，默认全开；设 false 恢复旧行为）：

        nav_quality: {smooth: true, smooth_step_m: 0.1, recovery: true, spin_rad_s: 0.6, backup_m: 0.15, wait_s: 3}

    - 路径平滑：A* 折线 → 等弧长重采样 → 平滑（贴近原路径 + 远离静态障碍，距离场来自导航器）；
    - 恢复行为：清除临时障碍层 → 等待 → 原地转一圈 → 后退（后方净空足够才做）→ 重定位。
    """
    import math
    import time as _time

    from emb_core.types import BaseVelocity
    from emb_mapping.path_smoothing import resample, smooth
    from emb_skills.nav_recovery import RecoveryPolicy

    c = dict(cfg or {})
    nav = agent.navigator
    out: dict[str, Any] = {}
    if c.get("smooth", True):
        step = float(c.get("smooth_step_m", 0.1))
        radius = float(getattr(nav.config, "robot_radius_m", 0.27)) * 0.8

        def hook(wps: list[tuple[float, float]]) -> list[tuple[float, float]]:
            sd = nav.static_distance
            if sd is None:  # 没有距离场：不能保证平滑后仍无碰撞，保持原路径
                return wps
            dense = resample(wps, step)
            sm = smooth(
                dense, sd, robot_radius=radius, iterations=int(c.get("smooth_iterations", 150))
            )
            return [(float(x), float(y)) for x, y in sm]

        nav.path_hook = hook
        out["smooth"] = True
    if c.get("recovery", True):
        base = agent.session.robot.base
        clock = agent.session.clock

        def drive(vx: float, wz: float, seconds: float) -> None:
            t_end = clock.now_s() + seconds
            while clock.now_s() < t_end:
                base.send_velocity(BaseVelocity(vx, 0.0, wz, clock.now_s()))
                clock.sleep_until_s(clock.now_s() + 0.05)
            base.stop()

        def clear_local() -> bool:
            planner = nav.planner
            if hasattr(planner, "_static"):
                from emb_mapping.planning import GridPlanner

                GridPlanner.__init__(planner, planner._static.copy(), planner.config)
                return True
            return False

        def wait() -> bool:
            clock.sleep_until_s(clock.now_s() + float(c.get("wait_s", 3.0)))
            return True

        def spin() -> bool:
            w = float(c.get("spin_rad_s", 0.6))
            if nav._clearance(0.0, math.pi) < 0.05:  # 周围太挤，转的时候手臂 / 车体可能刮到
                return False
            drive(0.0, w, 2 * math.pi / w)
            return True

        def back_up() -> bool:
            d = float(c.get("backup_m", 0.15))
            if nav._clearance(math.pi, 0.4) < d + 0.1:
                return False
            drive(-0.08, 0.0, d / 0.08)
            return True

        def clear_global() -> bool:
            ok = clear_local()
            loc = getattr(agent, "localizer", None)
            if loc is not None and hasattr(loc, "relocalize"):
                ok = bool(loc.relocalize()) or ok
            return ok

        nav.recovery = RecoveryPolicy(
            {
                "clear_local": clear_local,
                "wait": wait,
                "spin": spin,
                "back_up": back_up,
                "clear_global": clear_global,
            }
        )
        out["recovery"] = True
    # 加固 H2：定位器明确报告丢失（有 lost 属性，例如 FusedLocalizer）时停车等待；没有该属性的定位器不受影响
    loc = getattr(agent, "localizer", None)
    if c.get("localization_guard", True) and loc is not None and hasattr(loc, "lost"):
        nav.localization_ok = lambda: not bool(loc.lost)
        out["localization_guard"] = True
    _ = _time
    return out


class VoxelLayer:
    """代价地图的 3D 层：头部深度相机 → 稀疏体素 → 机器人高度范围内的占据（看到激光平面以上的桌面、悬空物）。"""

    name = "voxel"

    def __init__(
        self,
        agent: Any,
        z_min: float = 0.05,
        z_max: float = 1.4,
        period_s: float = 0.5,
        stride: int = 6,
    ) -> None:
        from emb_mapping.voxel import VoxelMap

        self.agent = agent
        self.vm = VoxelMap(0.05, max_range_m=3.0)
        self.z_min, self.z_max, self.period_s, self.stride = z_min, z_max, period_s, stride
        self._t = -1e9

    def refresh(self, now: float) -> None:
        if now - self._t < self.period_s:
            return
        self._t = now
        cam = self.agent.session.robot.cameras.get("head")
        if cam is None or self.agent.frames is None:
            return
        f = cam.read()
        if f.depth_m is None or f.intrinsics is None:
            return
        import numpy as np

        k, s = f.intrinsics, self.stride
        d = np.asarray(f.depth_m, float)[::s, ::s]
        h, w = np.asarray(f.depth_m).shape
        vs, us = np.mgrid[0:h:s, 0:w:s]
        ok = (d > 0.1) & (d < 3.0)
        z = d[ok]
        pc = np.stack([(us[ok] - k.cx) / k.fx * z, (vs[ok] - k.cy) / k.fy * z, z], axis=1)
        T = self.agent.T_world_cam()
        self.vm.insert(np.asarray(T.apply(pc)), np.asarray(T.translation_m))

    def update(self, master: Any, grid: Any) -> None:
        from emb_mapping.costmap import LETHAL

        for (ix, iy), _z in self.vm.height_map(self.z_min, self.z_max).items():
            x, y = (ix + 0.5) * self.vm.resolution_m, (iy + 0.5) * self.vm.resolution_m
            cx, cy = grid.world_to_cell(x, y)
            if grid.in_bounds(cx, cy):
                master[cy, cx] = LETHAL


def attach_costmap_dwa(agent: Any, cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """分层代价地图 + DWA 局部规划接入导航（产业级清单 1.3 / 1.5）。

        local_planner: {type: dwa, voxel: true, social: true, update_hz: 5, dwa: {v_max: 0.3, vy_max: 0.2, ...}}

    - 代价地图：静态层 + 激光障碍层（光线追踪清除、5 s 衰减）+ 禁行 / 慢行区 + 社交层（人群跟踪结果）+ 可选体素层 + 膨胀；
      以机器人为中心的局部窗口（`window_m`），按 `update_hz` 刷新（不是每个控制周期都重算）；
    - DWA：在代价地图上评估采样轨迹；返回的速度再经导航器的速度钩子（SSM / 人群 / 区域）与底盘安全链；
    - 无解（全部轨迹碰撞）时返回 None → 导航器用纯追踪指令，随后的阻挡检测 / 重规划 / 恢复行为照常工作。
    """
    import math

    import numpy as np

    from emb_mapping.costmap import (
        InflationLayer,
        KeepoutLayer,
        LayeredCostmap,
        ObstacleLayer,
        SocialLayer,
        StaticLayer,
    )
    from emb_mapping.occupancy import OccupancyGrid
    from emb_skills.local_planner import DwaConfig, plan

    c = dict(cfg or {})
    nav = agent.navigator
    planner = nav.planner

    def static_grid() -> Any:
        # 每次刷新时取（区域规则可能在挂载之后才加载：attach_zones 会设置 _zones_base = 未叠加禁行区的原图）
        return (
            getattr(planner, "_zones_base", None)
            or getattr(planner, "_static", None)
            or getattr(planner, "grid", None)
            or planner.base
        )  # GridPlanner 的原始地图在 .base

    win = float(c.get("window_m", 4.0))
    res = float(static_grid().resolution_m)
    obstacle = ObstacleLayer(max_range_m=win / 2, decay_s=float(c.get("decay_s", 5.0)))
    social = SocialLayer()
    layers: list[Any] = []
    voxel = VoxelLayer(agent) if c.get("voxel", False) else None
    state: dict[str, Any] = {"t": -1e9, "cm": None}
    dwa_keys = {
        k: v for k, v in dict(c.get("dwa") or {}).items() if k in DwaConfig.__dataclass_fields__
    }
    fcfg = getattr(nav.follower, "config", None)
    dwa_keys.setdefault("v_max", float(getattr(fcfg, "max_linear_m_s", 0.3)))
    dwa_keys.setdefault("w_max", float(getattr(fcfg, "max_angular_rad_s", 1.0)))
    dcfg = DwaConfig(**dwa_keys)
    period = 1.0 / max(1.0, float(c.get("update_hz", 5.0)))
    tracker = getattr(agent, "people_tracker", None)

    def local_grid(pose: Any) -> OccupancyGrid:
        static = static_grid()
        # 窗口原点对齐到全局格子（局部格与全局格一一对应，不做插值）
        ox, oy = static.origin_xy_m
        x0 = ox + round((pose.x_m - win / 2 - ox) / res) * res
        y0 = oy + round((pose.y_m - win / 2 - oy) / res) * res
        g = OccupancyGrid.empty([x0, y0, x0 + win, y0 + win], res)
        ix0, iy0 = static.world_to_cell(x0 + res / 2, y0 + res / 2)
        h, w = g.grid.shape
        H, W = static.grid.shape
        # 局部窗口与全局地图的重叠区域（两边各自的索引范围）
        sy0, sy1 = max(0, iy0), min(H, iy0 + h)
        sx0, sx1 = max(0, ix0), min(W, ix0 + w)
        if sy1 > sy0 and sx1 > sx0:
            g.grid[sy0 - iy0 : sy1 - iy0, sx0 - ix0 : sx1 - ix0] = static.grid[sy0:sy1, sx0:sx1]
        # 窗口超出全局地图的部分当作未知 = 不可通行（保守）
        known = np.zeros(g.grid.shape, bool)
        if sy1 > sy0 and sx1 > sx0:
            known[sy0 - iy0 : sy1 - iy0, sx0 - ix0 : sx1 - ix0] = True
        g.grid[~known] = 1
        return g

    def refresh(pose: Any, now: float) -> LayeredCostmap:
        g = local_grid(pose)
        prev = state.get("origin")
        if prev is not None and prev != g.origin_xy_m and obstacle.marks is not None:
            # 窗口移动：障碍标记按局部格索引保存 → 平移到新窗口（保留衰减记忆，移出窗口的丢弃）
            dx = int(round((g.origin_xy_m[0] - prev[0]) / res))
            dy = int(round((g.origin_xy_m[1] - prev[1]) / res))
            old, new = obstacle.marks, np.full(obstacle.marks.shape, -np.inf)
            h, w = old.shape
            if abs(dx) < w and abs(dy) < h:
                new[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)] = old[
                    max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)
                ]
            obstacle.marks = new
        state["origin"] = g.origin_xy_m
        angles, ranges = nav.scan() if nav.scan is not None else (np.zeros(0), np.zeros(0))
        obstacle.add_scan(g, (pose.x_m, pose.y_m, pose.yaw_rad), angles, ranges, now)
        social.people = (
            [(t.x[0], t.x[1], t.x[2], t.x[3]) for t in tracker.people()]
            if tracker is not None
            else []
        )
        if voxel is not None:
            try:
                voxel.refresh(now)
            except Exception:
                pass
        ls: list[Any] = [StaticLayer(g), obstacle]
        zones = getattr(agent, "zones", None)
        if zones is not None:
            ls.append(KeepoutLayer(zones))
        if c.get("social", True):
            ls.append(social)
        if voxel is not None:
            ls.append(voxel)
        ls.append(
            InflationLayer(float(nav.config.robot_radius_m), float(c.get("inflation_m", 0.6)))
        )
        cm = LayeredCostmap(g, ls)
        cm.update()
        layers[:] = ls
        return cm

    kind = str(c.get("type", "dwa"))
    controller = _make_controller(kind, c, fcfg)

    def costmap(pose: Any, now: float) -> LayeredCostmap:
        if now - state["t"] >= period or state["cm"] is None:
            state["cm"], state["t"] = refresh(pose, now), now
        return state["cm"]

    def local(
        pose: Any, vel: tuple[float, float, float], path: list[tuple[float, float]], now: float
    ) -> Any:
        cm = costmap(pose, now)
        if len(path) < 2:
            return None
        p3 = (pose.x_m, pose.y_m, pose.yaw_rad)
        if controller is None:
            r = plan(p3, vel, path, cm.cost, dcfg)
            return None if r is None else (r.vx, r.vy, r.wz)
        return controller(p3, vel, path, cm)

    if controller is not None and callable(getattr(controller, "reset", None)):
        local.reset = controller.reset  # type: ignore[attr-defined]
    nav.local_planner = local
    agent.local_costmap = state
    state["local_grid"] = local_grid  # 便于诊断 / 测试
    state["costmap"] = costmap
    _ = math
    return {kind: True, "voxel": voxel is not None}


def _make_controller(kind: str, c: Mapping[str, Any], fcfg: Any) -> Any:
    """控制导航待办 C3 ~ C5：局部控制器插件。返回 (pose3, vel, path, costmap) -> cmd | None；DWA 返回 None（内置）。"""
    v_max = float(getattr(fcfg, "max_linear_m_s", 0.3))
    w_max = float(getattr(fcfg, "max_angular_rad_s", 1.0))
    if kind == "dwa":
        return None
    if kind == "rpp":
        from emb_skills.rpp import RppConfig, command

        keys = {
            k: v for k, v in dict(c.get("rpp") or {}).items() if k in RppConfig.__dataclass_fields__
        }
        keys.setdefault("desired_v", v_max)
        keys.setdefault("w_max", w_max)
        rc = RppConfig(**keys)
        return lambda p, v, path, cm: command(p, v, path, cm.cost, rc)
    if kind == "mppi":
        from emb_skills.mppi import Mppi, MppiConfig, grid_cost

        keys = {
            k: v
            for k, v in dict(c.get("mppi") or {}).items()
            if k in MppiConfig.__dataclass_fields__
        }
        for k in ("noise_std", "v_max", "v_min"):
            if k in keys:
                keys[k] = tuple(float(x) for x in keys[k])
        mp = Mppi(MppiConfig(**keys))

        def run(p: Any, v: Any, path: Any, cm: Any) -> Any:
            g = cm.grid
            return mp.command(p, v, path, grid_cost(cm.master, g.origin_xy_m, g.resolution_m))

        run.reset = mp.reset  # type: ignore[attr-defined]
        return run
    if kind == "lqr":
        from emb_skills.lqr_tracker import LqrTracker, LqrTrackerConfig
        from emb_skills.rpp import RppConfig, _safe

        keys = {
            k: v
            for k, v in dict(c.get("lqr") or {}).items()
            if k in LqrTrackerConfig.__dataclass_fields__
        }
        keys.setdefault("v_ref", v_max)
        keys.setdefault("w_max", w_max)
        tr = LqrTracker(LqrTrackerConfig(**keys))
        guard = RppConfig()

        def run_lqr(p: Any, v: Any, path: Any, cm: Any) -> Any:
            cmd = tr.command(p, v, path)
            # LQR 不看障碍：沿指令前向仿真 1 s，会碰撞 → None（交给纯追踪 + 阻挡检测）
            return cmd if cmd is not None and _safe(p, cmd, cm.cost, guard) else None

        run_lqr.reset = tr.reset  # type: ignore[attr-defined]
        return run_lqr
    raise ValueError(f"未知局部控制器类型：{kind}（dwa / rpp / mppi / lqr）")


def attach_control_stack(agent: Any, nav_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """控制导航待办 E2：速度平滑器、碰撞监控、路径有效性检查、全局规划插件（各自按配置启用，默认全关）。

    velocity_smoother: {max_accel: [0.5, 0.5, 1.5], max_decel: [-0.8, -0.8, -2.0], ...}
    collision_monitor: {polygons: [{name: stop, action: stop, box: [0.0, 0.45, -0.3, 0.3]}, ...]}
    path_check: {period_s: 0.5, max_check_m: 2.0}           # 需要 local_planner（局部代价地图）
    global_planner: {type: hybrid_astar, min_turn_radius_m: 0.4} | {type: route, file: configs/nav/route.yaml}
    """
    import numpy as np

    from emb_core.types import BaseVelocity

    nav = agent.navigator
    out: dict[str, Any] = {}
    # 1. 指令滤波链：平滑器在前、碰撞监控在最后（监控的减速 / 停车不经过斜坡，立即生效）
    cm_cfg = nav_cfg.get("collision_monitor")
    vs_cfg = nav_cfg.get("velocity_smoother")
    if vs_cfg:
        from emb_core.velocity_smoother import SmootherConfig, VelocitySmoother

        d = dict(vs_cfg) if isinstance(vs_cfg, Mapping) else {}
        keys = {
            k: tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else v
            for k, v in d.items()
            if k in SmootherConfig.__dataclass_fields__
        }
        if "feedback" in keys:
            keys["feedback"] = str(keys["feedback"]).lower()
        vs = VelocitySmoother(SmootherConfig(**keys))

        closed = vs.config.feedback == "closed_loop"

        class _Smooth:
            def __call__(self, cmd: Any, pose: Any, now: float) -> Any:
                meas = None
                if closed:
                    try:
                        v = nav.base.read_state().velocity
                        meas = (v.vx_m_s, v.vy_m_s, v.wz_rad_s)
                    except Exception:  # 读不到里程计：本周期按开环
                        meas = None
                vx, vy, wz = vs.step((cmd.vx_m_s, cmd.vy_m_s, cmd.wz_rad_s), now, measured=meas)
                return BaseVelocity(vx, vy, wz, now)

            def reset(self) -> None:
                vs.reset()

        nav.cmd_filters.append(_Smooth())
        agent.velocity_smoother = vs
        out["velocity_smoother"] = True
    if cm_cfg and nav.scan is not None:
        from emb_safety.collision_monitor import CollisionMonitor

        mon = CollisionMonitor.from_config(dict(cm_cfg))
        # 第三轮 v5 / 迭代 v27：激光静默失效（电机停转 / 被遮挡 / 驱动吐全 inf）——"没有回波"不能当成"前方空旷"。
        # 有效点比例连续 min_valid_frames 帧低于 min_valid_ratio → 停车。默认 0 = 不检查（旧行为）
        from emb_safety.lidar_validity import ValidityLatch

        validity = ValidityLatch(
            float(dict(cm_cfg).get("min_valid_ratio", 0.0)),
            int(dict(cm_cfg).get("min_valid_frames", 3)),
        )

        # 扫描时间戳来源（可选）：nav.scan_stamp() -> 最新一圈的采集时刻；没有则不做过期检查
        # （不用"内容不变"判冻帧：无噪声仿真里机器人静止时扫描本来就不变，会误停）
        stamp_src = getattr(nav, "scan_stamp", None)

        def monitor(cmd: Any, pose: Any, now: float) -> Any:
            try:
                angles, ranges = nav.scan()
            except Exception:  # 激光读失败（驱动报数据过期）：停车
                nav.last_speed_reason = "collision_monitor:stale"
                return BaseVelocity(0.0, 0.0, 0.0, now)
            if validity.update(ranges):
                nav.last_speed_reason = (
                    "collision_monitor:stale"  # 与数据过期同一处理与错误码（E-DEV-002）
                )
                return BaseVelocity(0.0, 0.0, 0.0, now)
            stamp = stamp_src() if callable(stamp_src) else None
            r = mon.process(
                (cmd.vx_m_s, cmd.vy_m_s, cmd.wz_rad_s),
                CollisionMonitor.scan_points(angles, ranges),
                stamp=stamp,
                now=now,
            )
            if r.action:
                nav.last_speed_reason = f"collision_monitor:{r.zone}"
                sm = getattr(agent, "velocity_smoother", None)
                if sm is not None:  # 平滑器状态同步到被截断后的速度（解除后从这里重新加速，不跳变）
                    sm.v = [float(x) for x in r.cmd]
            return BaseVelocity(r.cmd[0], r.cmd[1], r.cmd[2], now)

        nav.cmd_filters.append(monitor)
        agent.collision_monitor = mon
        out["collision_monitor"] = True
    # 2. 路径有效性（需要局部代价地图）
    pc = nav_cfg.get("path_check")
    lc = getattr(agent, "local_costmap", None)
    if pc and lc is not None and "costmap" in lc:
        from emb_mapping.path_check import first_blocked

        d = dict(pc) if isinstance(pc, Mapping) else {}
        period = float(d.get("period_s", 0.5))
        max_m = float(d.get("max_check_m", 2.0))
        st = {"t": -1e9}

        def check(pose: Any, path: list[tuple[float, float]], now: float) -> bool:
            if now - st["t"] < period or len(path) < 2:
                return False
            st["t"] = now
            cm = lc["costmap"](pose, now)
            pts = [(pose.x_m, pose.y_m), *path[1:]]
            return (
                first_blocked(
                    pts, cm.cost, skip_m=float(nav.config.robot_radius_m), max_check_m=max_m
                )
                is not None
            )

        nav.path_check = check
        out["path_check"] = True
    # 3. 全局规划插件
    gp = dict(nav_cfg.get("global_planner") or {})
    kind = str(gp.get("type", "grid"))
    if kind == "hybrid_astar":
        from emb_mapping.hybrid_astar import HybridAStar, HybridConfig

        keys = {k: v for k, v in gp.items() if k in HybridConfig.__dataclass_fields__}
        hc = HybridConfig(**keys)
        cache: dict[str, Any] = {}

        def hybrid(start: Any, goal: Any, yaw: float) -> Any:
            inflated = nav.planner.inflated
            if cache.get("grid") is not inflated:  # 临时障碍 / 区域更新后重建
                cache["grid"], cache["h"] = inflated, HybridAStar(inflated, hc)
            p = nav.pose()
            return cache["h"].plan((start[0], start[1], p.yaw_rad), (goal[0], goal[1], yaw))

        nav.global_planner = hybrid
        out["global_planner"] = "hybrid_astar"
    elif kind == "route":
        from pathlib import Path

        from emb_mapping.route_graph import RouteGraph, RoutePlanner

        f = gp.get("file")
        graph = RouteGraph.load(Path(str(f))) if f else RouteGraph.from_dict(gp)
        rp = RoutePlanner(graph, nav.planner)
        nav.global_planner = lambda s, g, yaw: rp.plan(s, g)
        agent.route_planner = rp

        def route_speed(pose: Any, now: float) -> tuple[float, str]:
            if rp.last is None:
                return 1.0, ""
            lim = graph.speed_limit_at(rp.last, (pose.x_m, pose.y_m))
            fcfg = getattr(nav.follower, "config", None)
            vmax = float(getattr(fcfg, "max_linear_m_s", 0.4))
            if lim is None or lim >= vmax:
                return 1.0, ""
            return max(0.0, lim / vmax), "route_speed_limit"

        nav.speed_hooks.append(route_speed)
        out["global_planner"] = "route"
    elif kind == "dstar":
        # D* Lite：同一目标的重规划只更新变化的栅格（膨胀层每次 add_scan 后重建 → 与上次比较得到变化集合）
        from emb_mapping.dstar_lite import DStarLite
        from emb_mapping.planning import PlannedPath

        ds_state: dict[str, Any] = {}

        def dstar(start: Any, goal: Any, yaw: float) -> Any:
            pl = nav.planner
            g = pl.inflated
            occ = g.grid.astype(bool)
            s = g.world_to_cell(float(start[0]), float(start[1]))
            e = g.world_to_cell(float(goal[0]), float(goal[1]))
            if not (g.in_bounds(*s) and g.in_bounds(*e)) or occ[s[1], s[0]] or occ[e[1], e[0]]:
                raise PlanningError("D* Lite：起点 / 目标不可用，交给栅格 A*")
            d = ds_state.get("d")
            if d is None or ds_state.get("goal") != e or d.occ.shape != occ.shape:
                d = DStarLite(occ, s, e, getattr(pl, "_cell_cost", None))
                ds_state.update(d=d, goal=e)
            else:
                d.move_to(s)
                ys, xs = np.nonzero(d.occ != occ)
                d.update_cells([(int(x), int(y), bool(occ[y, x])) for x, y in zip(xs, ys)])
            cells = d.plan()
            if not cells:
                raise PlanningError("D* Lite 无路径")
            pts = [g.cell_to_world(ix, iy) for ix, iy in cells]
            pts[0], pts[-1] = (float(start[0]), float(start[1])), (float(goal[0]), float(goal[1]))
            way = pl._shortcut(pts) if hasattr(pl, "_shortcut") else pts
            length = sum(float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(way, way[1:]))
            return PlannedPath(tuple(way), len(cells), length, d.expansions)

        nav.global_planner = dstar
        agent.dstar_state = ds_state
        out["global_planner"] = "dstar"
    elif kind != "grid":
        raise ValueError(f"未知全局规划器类型：{kind}（grid / hybrid_astar / route / dstar）")
    _ = np
    return out


def attach_ssm(agent: Any, cfg: Mapping[str, Any] | None = None) -> None:
    """ISO/TS 15066 速度与分离监控（`emb_safety.ssm`）作为导航速度钩子：最近的**动态**障碍（人）距离 → 允许速度。
    与人群策略、区域慢行同时存在时取最小倍率（只收紧）。配置 `ssm: {v_human, t_react, a_stop, ...}`。"""
    import numpy as np

    from emb_safety.ssm import SsmParams, speed_scale

    nav = agent.navigator
    if nav.scan is None:
        return
    c = dict(cfg or {})
    fcfg = getattr(getattr(nav, "follower", None), "config", None)
    v_max = float(getattr(fcfg, "max_linear_m_s", 0.3))
    keys = {k: float(v) for k, v in c.items() if k in SsmParams.__dataclass_fields__}
    keys.setdefault("v_max", v_max)
    p = SsmParams(**keys)
    r0 = float(nav.config.robot_radius_m)

    # 迭代 v7 / v27：有效回波比例连续低于它 → 按"最近的人就在身边"处理（最保守倍率），而不是"没人"。默认 0 = 旧行为
    from emb_safety.lidar_validity import ValidityLatch

    validity = ValidityLatch(
        float(c.get("min_valid_ratio", 0.0)), int(c.get("min_valid_frames", 3))
    )

    def ssm_speed(pose: Pose2D, now: float) -> tuple[float, str]:
        angles, ranges = nav.scan()
        ok = np.isfinite(ranges)
        if validity.update(ranges):
            return speed_scale(0.0, p), "ssm:no_lidar"
        if not ok.any():
            return 1.0, ""
        edge = ranges - r0
        if nav.static_distance is not None:  # 只看动态障碍（家具不触发降速）
            ex = pose.x_m + np.where(ok, ranges, 0) * np.cos(angles + pose.yaw_rad)
            ey = pose.y_m + np.where(ok, ranges, 0) * np.sin(angles + pose.yaw_rad)
            ok &= nav.static_distance(ex, ey) > 0.12
        if not ok.any():
            return 1.0, ""
        d = float(np.min(edge[ok]))
        k = speed_scale(max(d, 0.0), p)
        return k, "ssm" if k < 1.0 else ""

    nav.speed_hooks.append(ssm_speed)


def attach_docking(agent: Any, cfg: Mapping[str, Any] | None = None) -> Any:
    """充电桩激光 V 形对准（`emb_skills.docking`）→ `agent.dock_controller`，由回充流程使用。"""
    from emb_core.types import BaseVelocity
    from emb_skills.docking import DockConfig, DockingController

    c = dict(cfg or {})
    keys = {k: v for k, v in c.items() if k in DockConfig.__dataclass_fields__}
    base = agent.session.robot.base
    clock = agent.session.clock

    def send(vx: float, vy: float, wz: float) -> None:
        base.send_velocity(BaseVelocity(vx, vy, wz, clock.now_s()))
        clock.sleep_until_s(clock.now_s() + 0.05)

    battery = getattr(agent, "battery", None)
    ctl = DockingController(
        agent.navigator.scan,
        send,
        (lambda: bool(battery.charging)) if battery is not None else (lambda: False),
        DockConfig(**keys),
    )
    agent.dock_controller = ctl
    return ctl


def attach_zones(agent: Any, zones: Any) -> None:
    """区域规则（产品待办 P3）：禁行区叠加进规划器静态层；慢行区通过速度钩子降速。

    区域变更后再调用一次即可（从原始静态地图重建，不会叠加两次）。
    """
    nav = agent.navigator
    planner = nav.planner
    base = getattr(planner, "_zones_base", None)
    if base is None:
        base = (
            getattr(planner, "_static", None) or getattr(planner, "grid", None) or planner.base
        ).copy()
        planner._zones_base = base
    p = nav.pose()
    blocked = zones.apply_keepout(base, (p.x_m, p.y_m))
    from emb_mapping.planning import GridPlanner

    if hasattr(planner, "_static"):
        planner._static = blocked.copy()
    GridPlanner.__init__(planner, blocked, planner.config)

    if not getattr(nav, "_zone_hook", False):

        def zone_speed(pose: Pose2D, now: float) -> tuple[float, str]:
            k = zones.speed_scale(pose.x_m, pose.y_m)
            return k, "slow_zone" if k < 1.0 else ""

        nav.speed_hooks.append(zone_speed)
        nav._zone_hook = True
