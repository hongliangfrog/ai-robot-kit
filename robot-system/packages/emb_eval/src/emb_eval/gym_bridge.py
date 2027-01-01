"""gymnasium 环境桥接：把 PushT / ALOHA 等官方基准包成 `Robot` + `TaskEnv`，走同一条 `emb eval`（S0 并行线 P）。

**状态：未验证（需要 gymnasium 与对应环境包，如 gym_pusht、gym_aloha）。**

时间模型（重要）：gym 环境自带离散时间步，桥接时每个控制周期对应 `env.step` 一次：
- 配置中 `loop.control_hz` 必须等于环境的 fps，`policy_period_s` 等于一步（1 / fps）；
- 动作在 `send_arm_command` 时缓存，在下一次 `read_observation` 时执行 `env.step`，
  因此"读观测 → 策略 → 下发"的顺序与真机一致；
- 奖励、终止、`info["is_success"]` 由 `GymSuccessTask` 读取作为判定，不进入策略观测。

动作语义：gym 环境的动作不一定是关节位置（PushT 是末端二维目标位置）。桥接把动作向量作为一台"虚拟机械臂"
`main` 的关节指令下发，关节名为 `a0..a{n-1}`；安全链使用 `pass_through`（只允许仿真）或按动作范围配置限位。

配置::

    robot:
      type: gym
      env_id: gym_pusht/PushT-v0
      env_kwargs: {obs_type: pixels_agent_pos}
      action_dim: 2
      state_key: agent_pos        # 观测字典中作为"关节状态"的键
      image_key: pixels           # 观测中的图像键（可为 None）
      camera_name: top
      fps: 10
    task: {type: gym_success}
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from emb_core.clock import Clock
from emb_core.errors import ConfigError, DeviceNotConnectedError, ValidationError
from emb_core.interfaces import Robot, SkillStatus
from emb_core.registry import BuildContext
from emb_core.types import CameraFrame, JointCommand, JointState, Observation
from emb_skills.loop import StepVerdict


class _GymArm:
    """把 gym 动作空间暴露为 `Arm`（只做数据转换，状态来自最近一次 env 观测）。"""

    def __init__(self, bridge: GymRobot, n: int) -> None:
        self.name = "main"
        self._bridge = bridge
        self._names = tuple(f"a{i}" for i in range(n))

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._names

    @property
    def is_connected(self) -> bool:
        return self._bridge.is_connected

    def connect(self) -> None:
        self._bridge.connect()

    def disconnect(self) -> None:
        self._bridge.disconnect()

    def read_state(self) -> JointState:
        return self._bridge.state()

    def send_command(self, cmd: JointCommand) -> None:
        self._bridge.queue_action(cmd)

    def set_position(self, q_rad: Any) -> None:  # 任务复位接口（gym 由 env.reset 复位）
        self._bridge.reset_env()


class GymRobot:
    """gymnasium 环境 → `Robot`。"""

    def __init__(
        self,
        env_id: str,
        action_dim: int,
        state_key: str,
        image_key: str | None = None,
        camera_name: str = "top",
        fps: float = 10.0,
        env_kwargs: Mapping[str, Any] | None = None,
        clock: Clock | None = None,
        env: Any = None,
    ) -> None:
        self._env_id = env_id
        self._kwargs = dict(env_kwargs or {})
        self._state_key = state_key
        self._image_key = image_key
        self._camera = camera_name
        self._dt = 1.0 / float(fps)
        self._clock = clock
        self._env: Any = env
        self._obs: Any = None
        self._pending: np.ndarray | None = None
        self._seed: int | None = None
        self.last_reward = 0.0
        self.terminated = False
        self.truncated = False
        self.last_info: dict[str, Any] = {}
        self._arm = _GymArm(self, int(action_dim))
        self._connected = False

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> GymRobot:
        params = dict(cfg)
        params.pop("safety", None)
        robot = cls(clock=ctx.clock, **params)
        ctx.extras["gym_robot"] = robot
        return robot

    # ---------------------------------------------------------------- Robot 接口

    @property
    def arms(self) -> Mapping[str, Any]:
        return {"main": self._arm}

    @property
    def cameras(self) -> Mapping[str, Any]:
        return {}

    @property
    def base(self) -> None:
        return None

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(f"main/{n}" for n in self._arm.joint_names)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self._connected:
            return
        if self._env is None:
            try:
                import gymnasium as gym

                import_name = self._env_id.split("/")[0]
                __import__(import_name)  # 注册环境（gym_pusht / gym_aloha）
            except ImportError as exc:
                raise ConfigError(
                    f"需要安装 gymnasium 和 {self._env_id.split('/')[0]}：{exc}"
                ) from exc
            self._env = gym.make(self._env_id, **self._kwargs)
        self._connected = True
        self.reset_env()

    def disconnect(self) -> None:
        if self._env is not None and self._connected:
            self._env.close()
        self._connected = False

    def seed(self, seed: int) -> None:
        self._seed = int(seed)

    def reset_env(self) -> None:
        if self._env is None:
            raise DeviceNotConnectedError("gym 环境未连接")
        self._obs, self.last_info = self._env.reset(seed=self._seed)
        self._seed = None
        self._pending = None
        self.terminated = self.truncated = False
        self.last_reward = 0.0

    def _now(self) -> float:
        return self._clock.now_s() if self._clock is not None else 0.0

    def queue_action(self, cmd: JointCommand) -> None:
        if cmd.num_joints != len(self._arm.joint_names):
            raise ValidationError(f"动作维度应为 {len(self._arm.joint_names)}")
        self._pending = None if cmd.hold else np.asarray(cmd.position_rad, dtype=np.float32)

    def _step_pending(self) -> None:
        if self._pending is None or self.terminated or self.truncated:
            return
        self._obs, reward, self.terminated, self.truncated, self.last_info = self._env.step(
            self._pending
        )
        self.last_reward = float(reward)
        self._pending = None

    def state(self) -> JointState:
        if not self._connected:
            raise DeviceNotConnectedError("gym 环境未连接")
        raw = self._obs[self._state_key] if isinstance(self._obs, Mapping) else self._obs
        q = np.asarray(raw, dtype=np.float64).reshape(-1)
        if q.shape[0] != len(self._arm.joint_names):
            # 控制循环按"虚拟机械臂"的关节名切分动作，状态维度必须与动作维度一致
            raise ConfigError(
                f"gym 观测 {self._state_key!r} 维度 {q.shape[0]} ≠ action_dim {len(self._arm.joint_names)}；"
                "该环境需要自定义状态映射"
            )
        return JointState(names=self._arm.joint_names, position_rad=q, stamp_s=self._now())

    def read_observation(self) -> Observation:
        if not self._connected:
            raise DeviceNotConnectedError("gym 环境未连接")
        self._step_pending()
        t = self._now()
        images: dict[str, CameraFrame] = {}
        if (
            self._image_key is not None
            and isinstance(self._obs, Mapping)
            and self._image_key in self._obs
        ):
            img = np.asarray(self._obs[self._image_key])
            if img.ndim == 3 and img.shape[2] == 3:
                images[self._camera] = CameraFrame(
                    color=img.astype(np.uint8), stamp_s=t, frame_id=self._camera
                )
        return Observation(stamp_s=t, joints={"main": self.state()}, images=images)

    def send_arm_command(self, arm: str, cmd: JointCommand) -> None:
        if arm != "main":
            raise ValidationError(f"gym 机器人只有 main，收到 {arm!r}")
        self.queue_action(cmd)


class GymSuccessTask:
    """以环境的 `info["is_success"]` / 终止标志判定（官方基准的成功定义）。"""

    def __init__(self, success_key: str = "is_success", name: str = "gym_success") -> None:
        self.name = name
        self._key = success_key
        self._robot: GymRobot | None = None
        self._max_reward = 0.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> GymSuccessTask:
        task = cls(**cfg)
        robot = ctx.extras.get("gym_robot")
        if not isinstance(robot, GymRobot):
            raise ConfigError("gym_success 任务需要 robot.type = gym")
        task._robot = robot
        return task

    def _require(self) -> GymRobot:
        if self._robot is None:
            raise ConfigError("gym_success 任务没有绑定 gym 机器人")
        return self._robot

    def reset(self, robot: Robot, rng: np.random.Generator, params: Mapping[str, Any]) -> None:
        r = self._require()
        r.seed(int(rng.integers(0, 2**31 - 1)))
        r.reset_env()
        self._max_reward = 0.0

    def augment(self, obs: Observation) -> Observation:
        return obs

    def check(self, obs: Observation, elapsed_s: float) -> StepVerdict | None:
        r = self._require()
        self._max_reward = max(self._max_reward, r.last_reward)
        if bool(r.last_info.get(self._key, False)):
            return StepVerdict(SkillStatus.SUCCEEDED, "env_success")
        if r.terminated:
            return StepVerdict(SkillStatus.FAILED, "env_terminated")
        if r.truncated:
            return StepVerdict(SkillStatus.FAILED, "env_truncated")
        return None

    def trial_info(self) -> Mapping[str, Any]:
        return {"max_reward": self._max_reward}
