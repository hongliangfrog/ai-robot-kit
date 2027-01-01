"""移动操作技能（ADR-0020）：到位后用一条手臂抓取 / 放置，另一条手臂保持收拢。

技能层只依赖接口：
- 目标位置来自**语义地图**（`ObjectLocator`，感知 → 地图），不是仿真真值；
- 机械臂基座位姿来自 `arm_frame(arm) -> T_world_base`（机器人本体运动学：底盘定位 × 安装位姿）；
- 动作执行统一走 `ControlLoop`（安全链逐臂过滤），不绕过安全。

抓取 / 放置轨迹：笛卡尔空间分段（接近 → 下降 → 闭合 → 抬起 / 下降 → 张开 → 退回），每段最小加加速度插值、
逐点逆运动学（与 `ScriptedPickPlacePolicy` 同一方法，已在 SO-101 上验证 60/60）。
`ArmMotionPolicy` 把整段关节轨迹按时间播放；非操作臂的动作为收拢姿态。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from emb_core.errors import PlanningError
from emb_core.geometry import Transform
from emb_core.gripper import GripperSpec
from emb_core.ik import IKOptions, solve_ik
from emb_core.interfaces import PolicySpec, Robot, SkillResult, SkillStatus
from emb_core.kinematics import KinematicChain
from emb_core.trajectory import duration_for, min_jerk
from emb_core.types import ActionChunk, FloatArray, Observation
from emb_safety.chain import SafetyChain
from emb_skills.loop import ControlLoop, LoopConfig, StepVerdict

ArmFrame = Callable[[str], FloatArray]  # arm -> T_world_base (4x4)
ObjectLocator = Callable[[str], FloatArray | None]  # 物体标签 -> 世界坐标 (3,)，找不到返回 None
SuccessCheck = Callable[[Observation], bool]


@dataclass(frozen=True)
class ArmModel:
    """一条机械臂的运动学、限位、夹爪和收拢姿态。"""

    chain: KinematicChain
    gripper: GripperSpec
    lower_rad: FloatArray  # 臂关节 + 夹爪（与机械臂 joint_names 同序）
    upper_rad: FloatArray
    stow_rad: FloatArray  # 收拢姿态（含夹爪）

    @property
    def n_chain(self) -> int:
        return int(self.chain.num_joints)


class ArmMotionPolicy:
    """播放多臂关节轨迹：`plans[arm]` 为 (T, n_arm)，超出末尾保持最后一行。"""

    def __init__(
        self, robot: Robot, plans: Mapping[str, FloatArray], dt_s: float, horizon: int = 10
    ) -> None:
        self._arms = list(robot.arms)
        names: list[str] = []
        for a in self._arms:
            names += [f"{a}/{j}" for j in robot.arms[a].joint_names]
        self._plans = {a: np.asarray(plans[a], dtype=np.float64) for a in self._arms}
        self._T = max(len(p) for p in self._plans.values())
        self._spec = PolicySpec(action_names=tuple(names), horizon=int(horizon), dt_s=float(dt_s))
        self._t0: float | None = None

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    @property
    def duration_s(self) -> float:
        return self._T * self._spec.dt_s

    def reset(self) -> None:
        self._t0 = None

    def elapsed_steps(self, stamp_s: float) -> int:
        return 0 if self._t0 is None else int(round((stamp_s - self._t0) / self._spec.dt_s))

    def act(self, obs: Observation) -> ActionChunk:
        if self._t0 is None:
            self._t0 = obs.stamp_s
        i0 = self.elapsed_steps(obs.stamp_s)
        rows = []
        for k in range(self._spec.horizon):
            parts = []
            for a in self._arms:
                p = self._plans[a]
                parts.append(p[min(i0 + k, len(p) - 1)])
            rows.append(np.concatenate(parts))
        return ActionChunk(obs.stamp_s, self._spec.dt_s, np.stack(rows), self._spec.action_names)


def _hold(q: FloatArray, n: int) -> FloatArray:
    return np.tile(np.asarray(q, dtype=np.float64), (max(1, n), 1))


class ArmPlanner:
    """笛卡尔分段轨迹 → 关节轨迹（单臂）。"""

    def __init__(
        self, model: ArmModel, dt_s: float, max_speed_m_s: float = 0.15, gripper_time_s: float = 0.6
    ) -> None:
        self.m = model
        self.dt = float(dt_s)
        self.vmax = float(max_speed_m_s)
        self.t_grip = float(gripper_time_s)
        self._ik = IKOptions(position_only=True, max_iterations=150)
        self._gi = model.gripper.index_in(list(model.chain.joint_names) + [model.gripper.joint])

    def joint_move(self, q0: FloatArray, q1: FloatArray, max_rad_s: float = 1.0) -> FloatArray:
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        dist = float(np.max(np.abs(q1 - q0)))
        steps = max(1, int(math.ceil(duration_for(dist, max_rad_s, 0.3) / self.dt)))
        return np.stack([q0 + min_jerk((k + 1) / steps) * (q1 - q0) for k in range(steps)])

    def cartesian(self, q0: FloatArray, p_base: FloatArray) -> FloatArray:
        """从 q0 沿直线移动 TCP 到 p_base（基座坐标系），夹爪不变。IK 失败抛 PlanningError。"""
        n = self.m.n_chain
        q0 = np.asarray(q0, float)
        a = self.m.chain.tcp_position_m(q0[:n])
        b = np.asarray(p_base, float)
        steps = max(
            1, int(math.ceil(duration_for(float(np.linalg.norm(b - a)), self.vmax) / self.dt))
        )
        rows = _hold(q0, steps)
        seed = q0[:n].copy()
        lo, hi = self.m.lower_rad[:n], self.m.upper_rad[:n]
        for k in range(steps):
            p = a + min_jerk((k + 1) / steps) * (b - a)
            r = solve_ik(self.m.chain, Transform(np.eye(3), p), seed, lo, hi, self._ik)
            if not r.success:
                raise PlanningError(
                    f"逆运动学失败：目标 {np.round(p, 3)}（基座系），误差 {r.position_error_m:.3f} m"
                )
            seed = r.q_rad
            rows[k, :n] = r.q_rad
        return rows

    def reach_seed(self, q0: FloatArray, p_base: FloatArray) -> FloatArray:
        """关节空间先移动到能直线到达 p_base 的位形（从收拢姿态出发时直线穿越自身不可行）。"""
        n = self.m.n_chain
        lo, hi = self.m.lower_rad[:n], self.m.upper_rad[:n]
        seeds = [np.asarray(q0, float)[:n], np.array([0.0, -0.3, 1.0, 0.8, 0.0])]
        # 基座朝向目标的 pan 角作为初值
        pan = math.atan2(float(p_base[1]), float(p_base[0]))
        seeds.append(np.array([pan, -0.3, 1.0, 0.8, 0.0]))
        for s in seeds:
            r = solve_ik(
                self.m.chain, Transform(np.eye(3), np.asarray(p_base, float)), s, lo, hi, self._ik
            )
            if r.success:
                q = np.asarray(q0, float).copy()
                q[:n] = r.q_rad
                return q
        # 产业级清单 1.6：固定初值都失败 → 阻尼最小二乘 + 零空间远离限位 + 随机重启（靠近奇异 / 边界时更稳）。
        # 只用于"接近点"这一个位形（之后的直线段仍由上面的逐点 IK 从这里连续跟踪，不会跳解）。
        from emb_core.ik_dls import IkOptions
        from emb_core.ik_dls import solve as solve_dls

        rd = solve_dls(
            self.m.chain,
            Transform(np.eye(3), np.asarray(p_base, float)),
            seeds[0],
            lo,
            hi,
            IkOptions(position_only=True, restarts=12, tol_pos_m=5e-4),
        )
        if rd.success:
            q = np.asarray(q0, float).copy()
            q[:n] = rd.q
            return q
        raise PlanningError(f"目标 {np.round(p_base, 3)}（基座系）不在机械臂工作空间内")

    def gripper(self, q0: FloatArray, opening: float) -> FloatArray:
        q0 = np.asarray(q0, float)
        g0 = float(q0[self._gi])
        g1 = self.m.gripper.position(opening)
        steps = max(1, int(math.ceil(self.t_grip / self.dt)))
        rows = _hold(q0, steps)
        for k in range(steps):
            rows[k, self._gi] = g0 + min_jerk((k + 1) / steps) * (g1 - g0)
        return rows


@dataclass(frozen=True)
class ManipConfig:
    approach_height_m: float = 0.08
    grasp_height_m: float = 0.0
    lift_height_m: float = 0.10
    place_height_m: float = 0.05
    max_speed_m_s: float = 0.15
    gripper_time_s: float = 0.6
    dt_s: float = 1.0 / 30.0
    settle_s: float = 0.5
    carry_reach_m: float = 0.16  # 拿着东西抬升时，TCP 在基座前方的最小距离


class ManipulationSkills:
    """`pick(object)` / `place(location)`：选臂、规划、执行、判定。"""

    def __init__(
        self,
        robot: Robot,
        safety: Mapping[str, SafetyChain],
        clock: Any,
        loop: LoopConfig,
        arms: Mapping[str, ArmModel],
        arm_frame: ArmFrame,
        locate: ObjectLocator,
        place_targets: Mapping[str, Callable[[], FloatArray | None]],
        holding_check: Callable[[str, str], bool] | None = None,
        config: ManipConfig | None = None,
        on_grasp: Callable[[str], None] | None = None,
        object_dims: Callable[[str], FloatArray | None] | None = None,
        place_resolver: Callable[[str], FloatArray | None] | None = None,
    ) -> None:
        self.robot = robot
        self.safety = dict(safety)
        self.clock = clock
        self.loop = loop
        self.arms = dict(arms)
        self.arm_frame = arm_frame
        self.locate = locate
        self.place_targets = dict(place_targets)
        self.holding_check = holding_check
        self.cfg = config or ManipConfig()
        self.holding: dict[str, str | None] = {a: None for a in self.arms}
        # 抓起物体后的回调（例如把语义地图中该物体的旧位置删掉，放下后重新观测）
        self.on_grasp = on_grasp
        # 控制循环录制回调（示教采集：`EpisodeRecorder.record`），为 None 时不录制
        self.record_hook: Any = None
        # 通用操作（ADR-0023）：物体尺寸 → 抓取参数；任意放置目标（"surface:<id>" / "near:<实例>"）→ 落点
        self.object_dims = object_dims
        self.place_resolver = place_resolver
        # 本次放置的松手高度（相对落点；None = ManipConfig.place_height_m）。放进容器时由上层设低一些
        self.release_height_m: float | None = None
        # 碰撞感知规划（差距 §2，arm_planner.py）：默认关闭（行为与以前完全一致）。
        # 开启后，从当前姿态到"接近点"的大范围移动由 RRT-Connect 在碰撞环境中规划，
        # 接近 → 抓取 → 抬起这几厘米的短直线仍用笛卡尔 IK（贴近物体时碰撞检查会把目标物体排除）。
        self.use_planner = False
        # arm → CollisionWorld（规划坐标系 = 该手臂基座系）；由上层根据世界模型构建
        self.collision_world: Callable[[str, str], Any] | None = None
        # arm → emb_core.collision.ArmCollisionModel
        self.collision_models: dict[str, Any] = {}
        self.last_motion_plan: Any = None
        # 无碰撞规划的时间参数化：min_jerk（旧行为）/ topp（B 样条 + 时间最优，产业级清单 1.1）
        self.motion_timing = "min_jerk"
        # 控制导航待办 P5：RRT 路径的轨迹优化（默认关）
        self.motion_trajopt = False
        # 轨迹执行容差（JTC 语义）：{"path": rad, "stopped_velocity": rad/s, "goal_time": s}；None = 旧行为
        self.trajectory_tolerance: dict[str, float] | None = None

    def _free_space_move(
        self, arm: str, pl: ArmPlanner, q0: FloatArray, q_goal: FloatArray, ignore: str = ""
    ) -> FloatArray:
        """大范围移动：开启规划时用碰撞感知 RRT，否则关节空间直接插值（旧行为）。"""
        if not self.use_planner or self.collision_world is None or arm not in self.collision_models:
            return pl.joint_move(q0, q_goal)
        from emb_skills.arm_planner import ArmMotionPlanner, MotionPlanConfig

        m = self.arms[arm]
        planner = ArmMotionPlanner(
            self.collision_models[arm],
            m.lower_rad,
            m.upper_rad,
            MotionPlanConfig(
                dt_s=self.cfg.dt_s,
                timing=self.motion_timing,
                trajopt=bool(getattr(self, "motion_trajopt", False)),
            ),
        )
        world = self.collision_world(arm, ignore)
        plan = planner.plan(q0, q_goal, world, ignore=(ignore,) if ignore else ())
        self.last_motion_plan = plan
        traj: FloatArray = plan.trajectory
        return traj

    def grasp_params(self, label: str) -> tuple[float, float, float]:
        """按物体尺寸自适应抓取参数：(抓取点相对物体中心的高度, 接近高度, 抬起高度)。

        高的物体（瓶子、杯子）抓中上部，避免只捏住底部而倾倒；扁的物体抓中心；接近高度随物体高度增加，
        保证夹爪从上方下降时不先碰到物体顶部。没有尺寸信息时用默认参数（与原先行为一致）。
        """
        c = self.cfg
        dims = self.object_dims(label) if self.object_dims is not None else None
        if dims is None:
            return c.grasp_height_m, c.approach_height_m, c.lift_height_m
        h = float(np.asarray(dims, float)[2])
        grasp = min(max(0.0, 0.25 * h), 0.04) if h > 0.05 else c.grasp_height_m
        approach = max(c.approach_height_m, h / 2 + 0.05)
        lift = max(c.lift_height_m, h + 0.04)
        return grasp, approach, lift

    def resolve_place(self, location: str) -> FloatArray | str | None:
        """放置目标落点；返回 "unknown" 表示没有这个目标（区别于"有这个目标但当前找不到"）。"""
        fn = self.place_targets.get(location)
        if fn is not None:
            return fn()
        if self.place_resolver is not None and ":" in location:
            return self.place_resolver(location)
        return "unknown"

    # ---------------------------------------------------------------- 工具

    def _to_base(self, arm: str, p_world: FloatArray) -> FloatArray:
        T = np.asarray(self.arm_frame(arm))
        out: FloatArray = (np.linalg.inv(T) @ np.append(np.asarray(p_world, float), 1.0))[:3]
        return out

    def _current(self) -> dict[str, FloatArray]:
        obs = self.robot.read_observation()
        return {a: np.asarray(obs.joint(a).position_rad, float) for a in self.robot.arms}

    def _gripper_index(self, arm: str) -> int:
        m = self.arms[arm]
        return m.gripper.index_in(list(m.chain.joint_names) + [m.gripper.joint])

    def _hold_target(self, arm: str, q: FloatArray) -> FloatArray:
        """保持指令：拿着东西的手臂夹爪指令为"闭合"（持续施加夹持力）。

        不能用夹爪实测位置作为指令：手指被物体挡住时实测位置 = 物体宽度，指令等于它就没有夹持力，物体会滑落。
        """
        out = np.asarray(q, dtype=np.float64).copy()
        if self.holding.get(arm) is not None:
            out[self._gripper_index(arm)] = self.arms[arm].gripper.position(0.0)
        return out

    def choose_arm(self, p_world: FloatArray, free_only: bool = True) -> str:
        """选离目标更近（基座系水平距离）且手空着的手臂。"""
        best, best_d = None, math.inf
        for a in self.arms:
            if free_only and self.holding.get(a) is not None:
                continue
            p = self._to_base(a, p_world)
            d = math.hypot(p[0], p[1]) + (0.05 if p[0] < 0.05 else 0.0)
            if d < best_d:
                best, best_d = a, d
        if best is None:
            raise PlanningError("没有空闲的手臂")
        return best

    def _run(
        self,
        arm: str,
        segments: list[FloatArray],
        success: SuccessCheck | None = None,
        abort: Callable[[], str] | None = None,
    ) -> SkillResult:
        """`abort()` 每个控制周期调用一次，返回非空原因即停止（例如拉抽屉时检测到卡住）。"""
        q_now = self._current()
        plan = np.vstack(segments)
        plans: dict[str, FloatArray] = {}
        for a in self.robot.arms:
            if a == arm:
                plans[a] = plan
            else:
                # 另一只手保持当前姿态（拿着东西时继续夹紧）
                plans[a] = _hold(self._hold_target(a, q_now[a]), 1)
        policy = ArmMotionPolicy(self.robot, plans, self.cfg.dt_s)
        loop_cfg = LoopConfig(
            control_hz=self.loop.control_hz,
            policy_period_s=self.loop.policy_period_s,
            timeout_s=policy.duration_s + self.cfg.settle_s + 2.0,
            executor_mode=self.loop.executor_mode,
            max_action_age_s=max(self.loop.max_action_age_s, 1.0),
        )
        loop = ControlLoop(self.robot, policy, self.safety, self.clock, loop_cfg)
        t_end: list[float | None] = [None]
        # 落地关节轨迹控制器的容差语义（ros2_control JTC）：跟踪误差超限 → 中止；终点要求停稳
        tol = self.trajectory_tolerance
        n_chain = self.arms[arm].n_chain
        prev_q: list[Any] = [None, None]

        def step_hook(obs: Observation, _: int) -> StepVerdict | None:
            if abort is not None:
                why = abort()
                if why:
                    return StepVerdict(SkillStatus.FAILED, why)
            k = policy.elapsed_steps(obs.stamp_s)
            q_meas = np.asarray(obs.joint(arm).position_rad, float)[:n_chain] if tol else None
            if tol and q_meas is not None and 0 < k < len(plan):
                err = float(np.max(np.abs(plan[k, :n_chain] - q_meas)))
                if err > float(tol.get("path", np.inf)):
                    return StepVerdict(
                        SkillStatus.FAILED, f"path_tolerance: 关节跟踪误差 {err:.3f} rad"
                    )
            if k < len(plan):
                return None
            t_done = obs.stamp_s if t_end[0] is None else t_end[0]
            t_end[0] = t_done
            stopped = True
            if tol and q_meas is not None:
                if prev_q[0] is not None and obs.stamp_s > prev_q[1]:
                    vel = float(np.max(np.abs(q_meas - prev_q[0]))) / (obs.stamp_s - prev_q[1])
                    stopped = vel <= float(tol.get("stopped_velocity", 0.05))
                else:
                    stopped = False
                prev_q[0], prev_q[1] = q_meas, obs.stamp_s
            if obs.stamp_s - t_done < self.cfg.settle_s:
                return None
            if not stopped and obs.stamp_s - t_done < self.cfg.settle_s + float(
                (tol or {}).get("goal_time", 1.0)
            ):
                return None  # 还在动：等停稳（最多 goal_time 秒）
            ok = success(obs) if success is not None else True
            return StepVerdict(
                SkillStatus.SUCCEEDED if ok else SkillStatus.FAILED,
                "done" if ok else "check_failed",
            )

        r = loop.run(step_hook=step_hook, record_hook=self.record_hook)
        return SkillResult(
            r.status, r.reason, r.duration_s, {"arm": arm, "safety_clamped": r.safety_clamped}
        )

    # ---------------------------------------------------------------- 技能

    def stow(self, arms: Sequence[str] | None = None) -> SkillResult:
        """手臂回到收拢姿态（导航前调用，拿着东西的手臂只收拢不张开夹爪）。"""
        q = self._current()
        planners = {a: ArmPlanner(m, self.cfg.dt_s) for a, m in self.arms.items()}
        plans = {}
        for a in self.robot.arms:
            if arms is not None and a not in arms:
                plans[a] = _hold(self._hold_target(a, q[a]), 1)
                continue
            start = self._hold_target(a, q[a])
            target = self._hold_target(a, self.arms[a].stow_rad)
            plans[a] = planners[a].joint_move(start, target)
        policy = ArmMotionPolicy(self.robot, plans, self.cfg.dt_s)
        loop_cfg = LoopConfig(
            control_hz=self.loop.control_hz,
            policy_period_s=self.loop.policy_period_s,
            timeout_s=policy.duration_s + 0.3,
            executor_mode=self.loop.executor_mode,
            max_action_age_s=max(self.loop.max_action_age_s, 1.0),
        )
        r = ControlLoop(self.robot, policy, self.safety, self.clock, loop_cfg).run()
        status = SkillStatus.SUCCEEDED if r.status is not SkillStatus.ABORTED else r.status
        return SkillResult(
            status, "stowed" if status is SkillStatus.SUCCEEDED else r.reason, r.duration_s
        )

    def pick(self, label: str) -> SkillResult:
        p = self.locate(label)
        if p is None:
            return SkillResult(SkillStatus.FAILED, f"not_found: {label}")
        try:
            arm = self.choose_arm(p)
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, str(exc))
        c = self.cfg
        pl = ArmPlanner(self.arms[arm], c.dt_s, c.max_speed_m_s, c.gripper_time_s)
        up = np.array([0.0, 0.0, 1.0])
        q0 = self._current()[arm]
        g_h, a_h, l_h = self.grasp_params(label)
        try:
            above = self._to_base(arm, p + up * a_h)
            grasp = self._to_base(arm, p + up * g_h)
            lift = self._to_base(arm, p + up * l_h)
            open_q = pl.gripper(q0, 1.0)
            q_seed = pl.reach_seed(open_q[-1], above)
            s1 = self._free_space_move(arm, pl, open_q[-1], q_seed, ignore=label)
            s2 = pl.cartesian(s1[-1], grasp)
            s3 = pl.gripper(s2[-1], 0.0)
            s4 = pl.cartesian(s3[-1], lift)
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, f"unreachable: {exc}", info={"arm": arm})

        def lifted(_: Observation) -> bool:
            return self.holding_check(arm, label) if self.holding_check else True

        r = self._run(arm, [open_q, s1, s2, s3, s4], lifted)
        if r.ok:
            self.holding[arm] = label
            if self.on_grasp is not None:
                self.on_grasp(label)
            return r
        if r.status is SkillStatus.FAILED and r.reason == "check_failed":
            # 空抓：张开夹爪回到物体上方，把失败原因交给上层（重新感知后重试）
            self.release(arm)
            return SkillResult(
                SkillStatus.FAILED, "grasp_missed", r.duration_s, {**dict(r.info), "arm": arm}
            )
        return r

    def release(self, arm: str) -> SkillResult:
        """张开夹爪并沿竖直方向抬起 5 cm（失败恢复：空抓后、或放置途中需要放弃时）。"""
        c = self.cfg
        pl = ArmPlanner(self.arms[arm], c.dt_s, c.max_speed_m_s, c.gripper_time_s)
        q0 = self._current()[arm]
        n = self.arms[arm].n_chain
        segs = [pl.gripper(q0, 1.0)]
        tcp = self.arms[arm].chain.tcp_position_m(q0[:n])
        try:
            segs.append(pl.cartesian(segs[-1][-1], tcp + np.array([0.0, 0.0, 0.05])))
        except PlanningError:
            pass
        self.holding[arm] = None
        return self._run(arm, segs)

    def still_holding(self, arm: str) -> bool:
        """搬运中检查：本体感觉判定手里是否还有东西（掉落检测）。"""
        if self.holding.get(arm) is None or self.holding_check is None:
            return False
        # 先原地夹紧一小段时间再读夹爪开度：抓取时"闭合"指令被安全链速度限制裁成"当前开度 − 单步上限"，
        # 导航期间没有控制循环刷新指令，物体掉了夹爪也只会停在那个中间开度，直接读会误判为"还拿着"。
        # 安全链会限制夹爪闭合速度：一段 gripper_time_s 可能还没合拢，这时读开度会把"已经掉了"误判成"还拿着"。
        # 反复夹紧，直到夹爪开度稳定（两轮之间变化 < 0.005 rad）或判定为空，最多 4 轮。
        gi = self._gripper_index(arm)
        steps = max(1, int(math.ceil(self.cfg.gripper_time_s / self.cfg.dt_s)))
        prev: float | None = None
        held = False
        for _ in range(4):
            q = self._hold_target(arm, self._current()[arm])
            r = self._run(arm, [_hold(q, steps)])
            if not r.ok:
                return False
            held = bool(self.holding_check(arm, str(self.holding[arm])))
            g = float(self._current()[arm][gi])
            if not held or (prev is not None and abs(g - prev) < 0.005):
                return held
            prev = g
        return held

    def place(self, location: str) -> SkillResult:
        arm = next((a for a, h in self.holding.items() if h is not None), None)
        if arm is None:
            return SkillResult(SkillStatus.FAILED, "not_holding")
        resolved = self.resolve_place(location)
        if isinstance(resolved, str):
            return SkillResult(SkillStatus.FAILED, f"unknown_location: {location}")
        if resolved is None:
            return SkillResult(SkillStatus.FAILED, f"location_not_found: {location}")
        p = np.asarray(resolved, dtype=np.float64)
        # 拿着的东西越高，放置时手要越高（抓取点在物体中上部：物体底面 = 落点）
        dims = self.object_dims(str(self.holding[arm])) if self.object_dims is not None else None
        if dims is not None:
            g_h, _, _ = self.grasp_params(str(self.holding[arm]))
            p = p + np.array([0.0, 0.0, float(np.asarray(dims, float)[2]) / 2 + g_h])
        c = self.cfg
        pl = ArmPlanner(self.arms[arm], c.dt_s, c.max_speed_m_s, c.gripper_time_s)
        up = np.array([0.0, 0.0, 1.0])
        q0 = self._current()[arm]
        closed = self.arms[arm].gripper.position(0.0)
        q0 = self._hold_target(arm, q0)
        drop = c.place_height_m if self.release_height_m is None else float(self.release_height_m)
        try:
            above = self._to_base(arm, p + up * (max(drop, c.place_height_m) + c.approach_height_m))
            lower = self._to_base(arm, p + up * drop)
            # 拿着东西时先竖直抬到放置高度之上，再水平移到目标上方：
            # 手里的物体离台面只有几厘米，关节空间直接插值会让物体扫到台面边缘被刮掉
            n = self.arms[arm].n_chain
            tcp0 = self.arms[arm].chain.tcp_position_m(q0[:n])
            # 中间点：肩前方至少 carry_reach_m、高度不低于放置上方点（收拢时 TCP 贴着肩，正上方在折叠死区内）
            lifted = np.array([max(tcp0[0], c.carry_reach_m), tcp0[1], max(tcp0[2], above[2])])
            segs: list[FloatArray] = []
            q = q0
            if lifted[2] - tcp0[2] > 1e-3:
                try:
                    segs.append(pl.cartesian(q, lifted))
                except PlanningError:
                    # 收拢姿态靠近关节限位，直线抬升不可行：关节空间移到正上方（两端都在肩部附近，扫掠小）
                    segs.append(pl.joint_move(q, pl.reach_seed(q, lifted)))
                q = segs[-1][-1]
            try:
                segs.append(pl.cartesian(q, above))
            except PlanningError:
                # 直线水平移动中途不可达：退回关节空间（已在安全高度之上）
                segs.append(pl.joint_move(q, pl.reach_seed(q, above)))
            segs.append(pl.cartesian(segs[-1][-1], lower))
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, f"unreachable: {exc}", info={"arm": arm})
        obj = self.holding[arm]
        for seg in segs:
            seg[:, pl._gi] = closed  # 移动中持续夹紧
        s_open = pl.gripper(segs[-1][-1], 1.0)
        # 松手后抬起：加固第 3 轮——原先这一段在 try 之外，直线 IK 失败会抛 PlanningError 直接打断整个任务
        # （物体其实已放好）。按"原路直线 → 竖直抬 5 cm → 关节空间回到下放前的位形"依次退让，都不行就原地不动
        lift_alts: list[FloatArray] = []
        try:
            lift_alts.append(pl.cartesian(s_open[-1], above))
        except PlanningError:
            n = self.arms[arm].n_chain
            tcp_low = self.arms[arm].chain.tcp_position_m(s_open[-1][:n])
            try:
                lift_alts.append(pl.cartesian(s_open[-1], tcp_low + up * 0.05))
            except PlanningError:
                back = segs[-2][-1].copy() if len(segs) >= 2 else s_open[-1].copy()
                back[pl._gi] = s_open[-1][pl._gi]  # 夹爪保持张开
                lift_alts.append(pl.joint_move(s_open[-1], back))
        r = self._run(arm, [*segs, s_open, *lift_alts])
        if r.status is not SkillStatus.ABORTED:
            self.holding[arm] = None
        return SkillResult(r.status, r.reason, r.duration_s, {**dict(r.info), "object": obj})
