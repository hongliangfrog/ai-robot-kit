"""评测任务环境（ADR-0012）。

`TaskEnv` 负责一次试验的三件事：
1. `reset`：把机器人放到初始状态、根据条件采样目标；
2. `augment`：给观测加上任务特征（目标等），策略通过 `PolicySpec.feature_keys` 读取；
3. `check`：每个控制周期判定成功 / 失败，返回 None 表示继续。

真机任务同样实现这个接口（人工复位、人工判定），评测执行器不变。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.interfaces import Robot, SkillStatus
from emb_core.registry import BuildContext
from emb_core.types import FloatArray, Observation, as_vector
from emb_skills.loop import StepVerdict


@runtime_checkable
class TaskEnv(Protocol):
    """评测任务。"""

    name: str

    def reset(self, robot: Robot, rng: np.random.Generator, params: Mapping[str, Any]) -> None:
        """开始一次试验。`params` 为评测条件的参数。"""
        ...

    def augment(self, obs: Observation) -> Observation:
        """给观测加任务特征。"""
        ...

    def check(self, obs: Observation, elapsed_s: float) -> StepVerdict | None:
        """判定是否结束。"""
        ...

    def trial_info(self) -> Mapping[str, Any]:
        """本次试验的附加信息（目标、误差等），写入试验记录。"""
        ...


class SimReachTask:
    """关节空间到达任务（仿真基线）。

    - 初始位形 `initial_q_rad`（条件参数可覆盖），要求机械臂实现 `set_position`（仿真设备）。
    - 目标 `goal_q_rad`（条件参数），可加均匀噪声 `noise_rad`（每次试验按种子采样）。
    - 成功：最大关节误差 < `tolerance_rad` 且连续保持 `hold_steps` 个周期。
    - 失败：出现 `failure_zone_rad`（可选，某关节超过该绝对值即判失败，模拟"碰撞区"）。
    """

    def __init__(
        self,
        arm: str = "main",
        initial_q_rad: Sequence[float] | None = None,
        tolerance_rad: float = 0.02,
        hold_steps: int = 3,
        goal_feature: str = "goal_q_rad",
        failure_zone_rad: float | None = None,
        name: str = "sim_reach",
    ) -> None:
        if tolerance_rad <= 0:
            raise ConfigError("tolerance_rad 必须为正")
        if hold_steps < 1:
            raise ConfigError("hold_steps 至少为 1")
        self.name = name
        self._arm = arm
        self._initial = None if initial_q_rad is None else as_vector(initial_q_rad, "initial_q_rad")
        self._tol = float(tolerance_rad)
        self._hold_steps = int(hold_steps)
        self._feature = goal_feature
        self._failure_zone = None if failure_zone_rad is None else float(failure_zone_rad)
        self._goal: FloatArray | None = None
        self._streak = 0
        self._final_error = float("nan")

    def reset(self, robot: Robot, rng: np.random.Generator, params: Mapping[str, Any]) -> None:
        if self._arm not in robot.arms:
            raise ConfigError(f"任务需要机械臂 {self._arm!r}，机器人只有 {list(robot.arms)}")
        arm = robot.arms[self._arm]
        n = len(arm.joint_names)
        if "goal_q_rad" not in params:
            raise ConfigError("SimReachTask 的评测条件需要 goal_q_rad")
        goal = np.array(as_vector(params["goal_q_rad"], "goal_q_rad", n))
        noise = float(params.get("noise_rad", 0.0))
        if noise > 0:
            goal = goal + rng.uniform(-noise, noise, size=n)
        initial = params.get("initial_q_rad", self._initial)
        q0 = np.zeros(n) if initial is None else np.asarray(as_vector(initial, "initial_q_rad", n))
        set_position = getattr(arm, "set_position", None)
        if not callable(set_position):
            raise ConfigError(f"机械臂 {self._arm} 不支持 set_position，SimReachTask 只能用于仿真")
        set_position(q0)
        self._goal = goal
        self._streak = 0
        self._final_error = float("nan")

    def _require_goal(self) -> FloatArray:
        if self._goal is None:
            raise ValidationError("任务尚未 reset")
        return self._goal

    def augment(self, obs: Observation) -> Observation:
        return obs.with_features(**{self._feature: self._require_goal()})

    def check(self, obs: Observation, elapsed_s: float) -> StepVerdict | None:
        goal = self._require_goal()
        q = np.asarray(obs.joint(self._arm).position_rad)
        err = float(np.max(np.abs(q - goal)))
        self._final_error = err
        if self._failure_zone is not None and float(np.max(np.abs(q))) > self._failure_zone:
            return StepVerdict(SkillStatus.FAILED, "entered_failure_zone")
        self._streak = self._streak + 1 if err < self._tol else 0
        if self._streak >= self._hold_steps:
            return StepVerdict(SkillStatus.SUCCEEDED, "reached")
        return None

    def trial_info(self) -> Mapping[str, Any]:
        goal = self._goal
        return {
            "goal_q_rad": [] if goal is None else [float(v) for v in goal],
            "final_error_rad": self._final_error,
        }


class SimPickPlaceTask:
    """仿真抓取放置任务（ADR-0016：只有任务能读场景真值，策略拿不到）。

    - `reset`：场景复位（按试验种子做域随机化）→ 物体放到条件指定的位置（可加噪声）→ 机械臂回初始位形。
    - `augment`：只加**非特权**特征：语言指令对应的目标区域中心 `target_xyz_m`（真机上由操作者 / 规划器给出）。
      物体位姿不加入观测。
    - `check`：
      - 成功：物体中心在目标区域（水平半径 `success_radius_m`、高度差 `success_height_m`）内连续 `hold_steps` 个周期；
      - 失败 `object_dropped`：物体低于桌面 `drop_height_m`；
      - 失败 `object_out_of_workspace`：物体离开工作区域半径 `workspace_radius_m`；
      - 其余由控制循环给出（超时 / 安全急停）。

    条件参数（评测协议 `params`）：
      `object`、`object_xy_m`、`object_noise_m`（各轴均匀 ±）、`object_yaw_noise_rad`（绕竖直轴均匀 ±）、
      `target`（目标物体名，如碗）或 `target_xyz_m`、`initial_q_rad`。
    """

    def __init__(
        self,
        arm: str = "main",
        object: str = "cube",
        target: str | None = "bowl",
        target_xyz_m: Sequence[float] | None = None,
        initial_q_rad: Sequence[float] | None = None,
        success_radius_m: float = 0.04,
        success_height_m: float = 0.06,
        hold_steps: int = 5,
        drop_height_m: float = -0.05,
        workspace_radius_m: float = 0.6,
        expose_target: bool = True,
        name: str = "sim_pick_place",
    ) -> None:
        if target is None and target_xyz_m is None:
            raise ConfigError("需要 target（目标物体名）或 target_xyz_m")
        self.name = name
        self._arm = arm
        self._object = object
        self._target = target
        self._target_xyz = (
            None if target_xyz_m is None else as_vector(target_xyz_m, "target_xyz_m", 3)
        )
        self._initial = None if initial_q_rad is None else as_vector(initial_q_rad, "initial_q_rad")
        self._r = float(success_radius_m)
        self._h = float(success_height_m)
        self._hold = int(hold_steps)
        self._drop = float(drop_height_m)
        self._ws = float(workspace_radius_m)
        self._expose = bool(expose_target)
        self._scene: Any = None
        self._goal: FloatArray | None = None
        self._obj_name = object
        self._streak = 0
        self._final: dict[str, Any] = {}

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> SimPickPlaceTask:
        task = cls(**cfg)
        task._scene = ctx.extras.get("scene")
        if task._scene is None:
            raise ConfigError(
                "SimPickPlaceTask 需要仿真场景（机器人配置中的 kinematic_scene_arm 或 mujoco + scene）"
            )
        return task

    def bind_scene(self, scene: Any) -> None:
        """测试中直接注入场景。"""
        self._scene = scene

    def _require_scene(self) -> Any:
        if self._scene is None:
            raise ConfigError("SimPickPlaceTask 没有绑定仿真场景")
        return self._scene

    def reset(self, robot: Robot, rng: np.random.Generator, params: Mapping[str, Any]) -> None:
        scene = self._require_scene()
        scene.reset(int(rng.integers(0, 2**31 - 1)))
        self._obj_name = str(params.get("object", self._object))
        if "object_xy_m" in params:
            xy = np.asarray(as_vector(params["object_xy_m"], "object_xy_m", 2))
            noise = float(params.get("object_noise_m", 0.0))
            if noise > 0:
                xy = xy + rng.uniform(-noise, noise, size=2)
            T = np.array(scene.object_pose(self._obj_name))
            T[:2, 3] = xy
            yaw_noise = float(params.get("object_yaw_noise_rad", 0.0))
            if (
                yaw_noise > 0
            ):  # 绕竖直轴随机转一个角度（学习策略的示教 / 评测用，learning-deploy-plan B1）
                a = float(rng.uniform(-yaw_noise, yaw_noise))
                c, s = np.cos(a), np.sin(a)
                T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ T[:3, :3]
            scene.set_object_pose(self._obj_name, T)
        target = params.get("target", self._target)
        if "target_xyz_m" in params:
            self._goal = np.asarray(as_vector(params["target_xyz_m"], "target_xyz_m", 3))
        elif target is not None:
            self._goal = np.asarray(scene.object_pose(str(target)))[:3, 3].copy()
        elif self._target_xyz is not None:
            self._goal = np.asarray(self._target_xyz)
        else:
            raise ConfigError("评测条件既没有 target 也没有 target_xyz_m")
        arm = robot.arms[self._arm]
        n = len(arm.joint_names)
        init = params.get("initial_q_rad", self._initial)
        q0 = np.zeros(n) if init is None else np.asarray(as_vector(init, "initial_q_rad", n))
        set_position = getattr(arm, "set_position", None)
        if not callable(set_position):
            raise ConfigError(
                f"机械臂 {self._arm} 不支持 set_position，SimPickPlaceTask 只能用于仿真"
            )
        set_position(q0)
        self._streak = 0
        self._final = {}

    def augment(self, obs: Observation) -> Observation:
        if self._goal is None:
            raise ValidationError("任务尚未 reset")
        return obs.with_features(target_xyz_m=self._goal) if self._expose else obs

    def check(self, obs: Observation, elapsed_s: float) -> StepVerdict | None:
        scene = self._require_scene()
        goal = self._goal
        if goal is None:
            raise ValidationError("任务尚未 reset")
        p = np.asarray(scene.object_pose(self._obj_name))[:3, 3]
        horiz = float(np.linalg.norm(p[:2] - goal[:2]))
        self._final = {
            "object_xyz_m": [float(v) for v in p],
            "target_xyz_m": [float(v) for v in goal],
            "horizontal_error_m": horiz,
        }
        if p[2] < self._drop:
            return StepVerdict(SkillStatus.FAILED, "object_dropped")
        if float(np.linalg.norm(p[:2])) > self._ws:
            return StepVerdict(SkillStatus.FAILED, "object_out_of_workspace")
        attached = getattr(scene, "attached", None)
        inside = (
            horiz < self._r and abs(float(p[2] - goal[2])) < self._h and attached != self._obj_name
        )
        self._streak = self._streak + 1 if inside else 0
        if self._streak >= self._hold:
            return StepVerdict(SkillStatus.SUCCEEDED, "placed")
        return None

    def trial_info(self) -> Mapping[str, Any]:
        return dict(self._final)
