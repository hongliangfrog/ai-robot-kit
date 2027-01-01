"""技能：有明确成功 / 失败判据的行为单元，供任务层编排。

- `PolicySkill`：用策略执行一段操作（抓取、放置等），由判据函数决定成功。
- `JointMoveSkill`：关节空间移动到指定位形（复位、到预备姿态）。
- `BaseMoveSkill`：底盘按里程计移动到相对位姿（简单的 P 控制，真实导航由 Nav2 负责）。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from emb_core.clock import Clock, RateTimer
from emb_core.errors import ValidationError
from emb_core.interfaces import Policy, Robot, SkillResult, SkillStatus
from emb_core.types import BaseVelocity, Observation, Pose2D, wrap_angle_rad
from emb_policies.scripted import GoalReachPolicy
from emb_safety.chain import SafetyChain
from emb_skills.loop import ControlLoop, LoopConfig, LoopResult, StepVerdict

SuccessCheck = Callable[[Observation], bool]


def _result(loop: LoopResult) -> SkillResult:
    info = {
        "steps": loop.steps,
        "safety_clamped": loop.safety_clamped,
        "safety_estops": loop.safety_estops,
    }
    return SkillResult(
        status=loop.status, reason=loop.reason, duration_s=loop.duration_s, info=info
    )


class PolicySkill:
    """用策略执行，直到 `success(obs)` 为真或超时。"""

    def __init__(
        self,
        name: str,
        robot: Robot,
        policy: Policy,
        safety: Mapping[str, SafetyChain],
        clock: Clock,
        loop: LoopConfig,
        success: SuccessCheck,
        features: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self.name = name
        self._loop = ControlLoop(robot, policy, safety, clock, loop)
        self._success = success
        self._features = features

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        extra = dict(self._features(args)) if self._features else {}

        def obs_hook(obs: Observation) -> Observation:
            return obs.with_features(**extra) if extra else obs

        def step_hook(obs: Observation, _: int) -> StepVerdict | None:
            return StepVerdict(SkillStatus.SUCCEEDED, "success") if self._success(obs) else None

        return _result(self._loop.run(obs_hook=obs_hook, step_hook=step_hook))


class JointMoveSkill:
    """关节空间移动到 `args["q_rad"]`，误差小于 `tolerance_rad` 视为成功。"""

    def __init__(
        self,
        robot: Robot,
        safety: Mapping[str, SafetyChain],
        clock: Clock,
        loop: LoopConfig,
        arm: str = "main",
        tolerance_rad: float = 0.02,
        max_step_rad: float = 0.05,
        name: str = "move_joints",
    ) -> None:
        self.name = name
        self._robot = robot
        self._safety = safety
        self._clock = clock
        self._loop_cfg = loop
        self._arm = arm
        self._tol = float(tolerance_rad)
        self._max_step = float(max_step_rad)

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        goal = np.asarray(args["q_rad"], dtype=np.float64)
        arm_dev = self._robot.arms[self._arm]
        if goal.shape != (len(arm_dev.joint_names),):
            raise ValidationError(f"q_rad 维度应为 {len(arm_dev.joint_names)}")
        names = tuple(f"{self._arm}/{j}" for j in arm_dev.joint_names)
        policy = GoalReachPolicy(
            names,
            arms=(self._arm,),
            gain=1.0,
            max_step_rad=self._max_step,
            horizon=1,
            dt_s=1.0 / self._loop_cfg.control_hz,
        )
        safety = {self._arm: self._safety[self._arm]}
        view = _SingleArmView(self._robot, self._arm)
        loop = ControlLoop(view, policy, safety, self._clock, self._loop_cfg)

        def obs_hook(obs: Observation) -> Observation:
            return obs.with_features(goal_q_rad=goal)

        def step_hook(obs: Observation, _: int) -> StepVerdict | None:
            err = float(np.max(np.abs(np.asarray(obs.joint(self._arm).position_rad) - goal)))
            return StepVerdict(SkillStatus.SUCCEEDED, "reached") if err < self._tol else None

        return _result(loop.run(obs_hook=obs_hook, step_hook=step_hook))


class _SingleArmView:
    """只暴露一个机械臂的机器人视图（其他机械臂保持不动、不受控）。"""

    def __init__(self, robot: Robot, arm: str) -> None:
        self._robot = robot
        self._arm = arm

    @property
    def arms(self) -> Mapping[str, Any]:
        return {self._arm: self._robot.arms[self._arm]}

    @property
    def cameras(self) -> Mapping[str, Any]:
        return self._robot.cameras

    @property
    def base(self) -> Any:
        return self._robot.base

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(f"{self._arm}/{j}" for j in self._robot.arms[self._arm].joint_names)

    def connect(self) -> None:
        self._robot.connect()

    def disconnect(self) -> None:
        self._robot.disconnect()

    def read_observation(self) -> Observation:
        return self._robot.read_observation()

    def send_arm_command(self, arm: str, cmd: Any) -> None:
        self._robot.send_arm_command(arm, cmd)


class BaseMoveSkill:
    """底盘按里程计移动到相对当前位姿的目标 `args = {dx_m, dy_m, dyaw_rad}`。

    简单的比例控制 + 速度限幅，用于仿真联调和短距离停靠微调；
    真实场景的导航由 Nav2 负责（第 5 个月以后）。
    """

    def __init__(
        self,
        robot: Robot,
        clock: Clock,
        control_hz: float = 20.0,
        timeout_s: float = 20.0,
        k_lin: float = 1.0,
        k_ang: float = 1.5,
        max_linear_m_s: float = 0.2,
        max_angular_rad_s: float = 0.8,
        tolerance_m: float = 0.02,
        tolerance_rad: float = 0.03,
        name: str = "move_base",
    ) -> None:
        if robot.base is None:
            raise ValidationError("机器人没有底盘")
        self.name = name
        self._robot = robot
        self._clock = clock
        self._hz = float(control_hz)
        self._timeout = float(timeout_s)
        self._k_lin, self._k_ang = float(k_lin), float(k_ang)
        self._vmax, self._wmax = float(max_linear_m_s), float(max_angular_rad_s)
        self._tol_m, self._tol_rad = float(tolerance_m), float(tolerance_rad)

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        base = self._robot.base
        if base is None:
            raise ValidationError("机器人没有底盘")
        start = base.read_state().pose
        rel = Pose2D(
            float(args.get("dx_m", 0.0)),
            float(args.get("dy_m", 0.0)),
            float(args.get("dyaw_rad", 0.0)),
        )
        goal = start.compose(rel)
        timer = RateTimer(self._clock, self._hz)
        t0 = self._clock.now_s()
        dist = math.inf
        try:
            while self._clock.now_s() - t0 < self._timeout:
                pose = base.read_state().pose
                err = pose.inverse().compose(goal)  # 目标在底盘坐标系中的位置
                dist = math.hypot(err.x_m, err.y_m)
                if dist < self._tol_m and abs(err.yaw_rad) < self._tol_rad:
                    base.stop()
                    elapsed = self._clock.now_s() - t0
                    return SkillResult(SkillStatus.SUCCEEDED, "reached", elapsed, {"error_m": dist})
                vx, vy = self._k_lin * err.x_m, self._k_lin * err.y_m
                scale = min(1.0, self._vmax / math.hypot(vx, vy)) if (vx or vy) else 1.0
                wz = max(-self._wmax, min(self._wmax, self._k_ang * wrap_angle_rad(err.yaw_rad)))
                base.send_velocity(BaseVelocity(vx * scale, vy * scale, wz, self._clock.now_s()))
                timer.sleep()
        except Exception:
            base.stop()
            raise
        base.stop()
        # 超时也带上剩余误差：调用方（如停靠微调）可以按自己的容差判断「已经够近了」
        return SkillResult(
            SkillStatus.FAILED, "timeout", self._clock.now_s() - t0, {"error_m": dist}
        )


def joint_targets(names: Sequence[str], values: Sequence[float]) -> dict[str, float]:
    """辅助：把关节名和数值组成字典（用于日志和报告）。"""
    return {n: float(v) for n, v in zip(names, values, strict=True)}
