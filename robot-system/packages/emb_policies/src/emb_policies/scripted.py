"""不需要学习的策略：用于仿真基线、流程联调、专家示教和测试。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from emb_core.errors import ValidationError
from emb_core.interfaces import PolicySpec
from emb_core.types import ActionChunk, FloatArray, Observation, as_vector


def _flatten_joints(obs: Observation, arms: Sequence[str]) -> FloatArray:
    return np.concatenate([np.asarray(obs.joint(a).position_rad) for a in arms])


class HoldPolicy:
    """保持当前位置。"""

    def __init__(
        self,
        action_names: Sequence[str],
        arms: Sequence[str] = ("main",),
        horizon: int = 1,
        dt_s: float = 0.1,
    ) -> None:
        self._arms = tuple(arms)
        self._spec = PolicySpec(
            action_names=tuple(action_names), horizon=int(horizon), dt_s=float(dt_s)
        )

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> ActionChunk:
        q = _flatten_joints(obs, self._arms)
        return ActionChunk(
            obs.stamp_s,
            self._spec.dt_s,
            np.tile(q, (self._spec.horizon, 1)),
            self._spec.action_names,
        )


class GoalReachPolicy:
    """把关节位置按比例拉向目标位形，每步位移不超过 `max_step_rad`。

    目标来自观测的附加特征 `goal_feature`（关节空间，维度与动作一致）。
    这是评测流程的确定性基线，也用于验证控制循环、安全链和执行器的配合。
    """

    def __init__(
        self,
        action_names: Sequence[str],
        goal_feature: str = "goal_q_rad",
        arms: Sequence[str] = ("main",),
        gain: float = 0.5,
        max_step_rad: float = 0.1,
        horizon: int = 5,
        dt_s: float = 0.1,
    ) -> None:
        if not 0 < gain <= 1:
            raise ValidationError(f"gain 应在 (0, 1]：{gain}")
        if max_step_rad <= 0:
            raise ValidationError("max_step_rad 必须为正")
        self._arms = tuple(arms)
        self._goal = goal_feature
        self._gain = float(gain)
        self._max_step = float(max_step_rad)
        self._spec = PolicySpec(
            action_names=tuple(action_names),
            feature_keys=(goal_feature,),
            horizon=int(horizon),
            dt_s=float(dt_s),
        )

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> ActionChunk:
        if self._goal not in obs.features:
            raise ValidationError(f"观测缺少目标特征 {self._goal!r}")
        q = _flatten_joints(obs, self._arms)
        goal = np.asarray(obs.features[self._goal])
        if goal.shape != q.shape:
            raise ValidationError(f"目标维度 {goal.shape} 与关节维度 {q.shape} 不一致")
        steps = []
        cur = q.copy()
        for _ in range(self._spec.horizon):
            delta = np.clip(self._gain * (goal - cur), -self._max_step, self._max_step)
            cur = cur + delta
            steps.append(cur.copy())
        return ActionChunk(obs.stamp_s, self._spec.dt_s, np.stack(steps), self._spec.action_names)


class ReplayPolicy:
    """按时间回放一段录制的动作序列（与当前观测无关），用于复现示教轨迹。"""

    def __init__(
        self, action_names: Sequence[str], actions_rad: Any, dt_s: float, horizon: int = 10
    ) -> None:
        arr = np.asarray(actions_rad, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(action_names) or arr.shape[0] < 1:
            raise ValidationError(
                f"actions_rad 形状应为 (T, {len(action_names)})，实际 {arr.shape}"
            )
        self._actions = arr
        self._spec = PolicySpec(
            action_names=tuple(action_names), horizon=int(horizon), dt_s=float(dt_s)
        )
        self._t0: float | None = None

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    def reset(self) -> None:
        self._t0 = None

    def act(self, obs: Observation) -> ActionChunk:
        if self._t0 is None:
            self._t0 = obs.stamp_s
        start = round((obs.stamp_s - self._t0) / self._spec.dt_s)
        idx = np.clip(np.arange(start, start + self._spec.horizon), 0, self._actions.shape[0] - 1)
        return ActionChunk(
            obs.stamp_s, self._spec.dt_s, self._actions[idx], self._spec.action_names
        )

    @property
    def finished_at_s(self) -> float | None:
        if self._t0 is None:
            return None
        return float(self._t0 + (self._actions.shape[0] - 1) * self._spec.dt_s)


class OffsetPolicy:
    """在另一个关节向量上加固定偏移（用于测试和标定辅助）。"""

    def __init__(
        self,
        action_names: Sequence[str],
        offset_rad: Sequence[float],
        arms: Sequence[str] = ("main",),
    ) -> None:
        self._offset = as_vector(offset_rad, "offset_rad", len(action_names))
        self._arms = tuple(arms)
        self._spec = PolicySpec(action_names=tuple(action_names))

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    def reset(self) -> None:
        pass

    def act(self, obs: Observation) -> ActionChunk:
        q = _flatten_joints(obs, self._arms) + self._offset
        return ActionChunk(obs.stamp_s, self._spec.dt_s, q, self._spec.action_names)


# ---------------------------------------------------------------- 抓取放置专家


class ScriptedPickPlacePolicy:
    """脚本抓取放置专家（生成仿真示教用，ADR-0016：读场景真值，**不参与学习策略的评测对比**）。

    状态机：approach（物体上方）→ descend → close → lift → transfer（目标上方）→ lower → open → retreat → done。
    每段在笛卡尔空间用最小加加速度插值，逐点求逆运动学（上一点的解作初值，保证轨迹连续）；
    整段关节轨迹在进入该段时一次算好，`act()` 只按时间取出一个动作块。

    - `position_only=True`：欠驱动机械臂（SO-101 5 个臂关节）只约束位置，末端朝下由初值附近的解保证。
    - `noise_rad`：给关节轨迹加平滑噪声，让示教更接近人类数据的多样性；`pause_prob`：段间随机停顿。
    - 逆运动学失败时策略进入 `failed` 状态并保持当前位置，示教如实记为失败。
    """

    PHASES = (
        "approach",
        "descend",
        "close",
        "lift",
        "transfer",
        "lower",
        "open",
        "retreat",
        "done",
    )

    def __init__(
        self,
        action_names: Sequence[str],
        scene: Any,
        chain: Any,
        gripper: Any,
        lower_rad: Sequence[float],
        upper_rad: Sequence[float],
        object: str = "cube",
        target: str = "bowl",
        arm: str = "main",
        approach_height_m: float = 0.08,
        grasp_height_m: float = 0.0,
        place_height_m: float = 0.04,
        max_speed_m_s: float = 0.15,
        gripper_time_s: float = 0.5,
        horizon: int = 10,
        dt_s: float = 1.0 / 30.0,
        position_only: bool = True,
        noise_rad: float = 0.0,
        pause_prob: float = 0.0,
        seed: int = 0,
    ) -> None:
        from emb_core.ik import IKOptions

        self._names = tuple(action_names)
        self._scene = scene
        self._chain = chain
        self._gripper = gripper
        self._lo = np.asarray(lower_rad, dtype=np.float64)
        self._hi = np.asarray(upper_rad, dtype=np.float64)
        self._object, self._target, self._arm = object, target, arm
        self._h_app, self._h_grasp, self._h_place = (
            float(approach_height_m),
            float(grasp_height_m),
            float(place_height_m),
        )
        self._vmax = float(max_speed_m_s)
        self._t_grip = float(gripper_time_s)
        self._noise = float(noise_rad)
        self._pause = float(pause_prob)
        self._seed = int(seed)
        self._ik_opt = IKOptions(position_only=position_only, max_iterations=100)
        self._n_chain = int(chain.num_joints)
        self._gi = gripper.index_in([n.split("/", 1)[-1] for n in self._names])
        self._spec = PolicySpec(action_names=self._names, horizon=int(horizon), dt_s=float(dt_s))
        self.reset()

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def failed(self) -> bool:
        return self._phase == "failed"

    def reset(self) -> None:
        self._phase = "approach"
        self._plan: FloatArray | None = None  # (T, D) 当前段的关节轨迹
        self._plan_t0 = 0.0
        self._rng = np.random.default_rng(self._seed)
        self._seed += 1  # 每个 episode 不同但可复现

    # ---------------------------------------------------------------- 规划

    def _base_frame(self) -> FloatArray:
        return np.linalg.inv(np.asarray(self._scene.T_world_base(self._arm)))

    def _in_base(self, p_world: FloatArray) -> FloatArray:
        out: FloatArray = (self._base_frame() @ np.append(p_world, 1.0))[:3]
        return out

    def _goal_xyz(self, phase: str) -> FloatArray:
        obj = np.asarray(self._scene.object_pose(self._object))[:3, 3]
        tgt = np.asarray(self._scene.object_pose(self._target))[:3, 3]
        up = np.array([0.0, 0.0, 1.0])
        return {
            "approach": obj + up * self._h_app,
            "descend": obj + up * self._h_grasp,
            "lift": obj + up * self._h_app,
            "transfer": tgt + up * self._h_app,
            "lower": tgt + up * self._h_place,
            "retreat": tgt + up * self._h_app,
        }[phase]

    def _plan_segment(self, q_now: FloatArray, phase: str) -> FloatArray | None:
        from emb_core.geometry import Transform
        from emb_core.ik import solve_ik
        from emb_core.trajectory import duration_for, min_jerk

        dt = self._spec.dt_s
        n = self._n_chain
        grip_now = float(q_now[self._gi])
        if phase in ("close", "open"):
            g1 = self._gripper.position(0.0 if phase == "close" else 1.0)
            steps = max(1, int(math.ceil(self._t_grip / dt)))
            rows = np.tile(q_now, (steps, 1))
            for k in range(steps):
                rows[k, self._gi] = grip_now + min_jerk((k + 1) / steps) * (g1 - grip_now)
            return rows
        p0 = self._chain.tcp_position_m(q_now[:n])
        p1 = self._in_base(self._goal_xyz(phase))
        dur = duration_for(float(np.linalg.norm(p1 - p0)), self._vmax)
        steps = max(1, int(math.ceil(dur / dt)))
        rows = np.tile(q_now, (steps, 1))
        q_seed = q_now[:n].copy()
        for k in range(steps):
            p = p0 + min_jerk((k + 1) / steps) * (p1 - p0)
            r = solve_ik(
                self._chain,
                Transform(np.eye(3), p),
                q_seed,
                self._lo[:n],
                self._hi[:n],
                self._ik_opt,
            )
            if not r.success:
                return None
            q_seed = r.q_rad
            rows[k, :n] = r.q_rad
            rows[k, self._gi] = grip_now
        if self._noise > 0:
            # 平滑噪声：正弦包络，起止为零，不破坏段首尾的连续性
            env = np.sin(np.linspace(0.0, math.pi, steps))[:, None]
            rows[:, :n] += env * self._rng.normal(0.0, self._noise, size=(1, n))
        if self._pause > 0 and self._rng.random() < self._pause:
            hold = int(self._rng.integers(3, 15))
            rows = np.vstack([np.tile(q_now, (hold, 1)), rows])
        return rows

    # ---------------------------------------------------------------- Policy

    def act(self, obs: Observation) -> ActionChunk:
        q = np.asarray(obs.joint(self._arm).position_rad, dtype=np.float64)
        t = obs.stamp_s
        dt = self._spec.dt_s
        if self._phase in ("done", "failed"):
            return ActionChunk(t, dt, np.tile(q, (self._spec.horizon, 1)), self._names)
        if self._plan is None:
            plan = self._plan_segment(q, self._phase)
            if plan is None:
                self._phase = "failed"
                return ActionChunk(t, dt, np.tile(q, (self._spec.horizon, 1)), self._names)
            self._plan, self._plan_t0 = plan, t
        i = int(round((t - self._plan_t0) / dt))
        if i >= len(self._plan):
            # 本段结束：进入下一段，下一次 act 重新规划（从实际位置出发，吸收跟踪误差）
            self._phase = self.PHASES[self.PHASES.index(self._phase) + 1]
            last = self._plan[-1]
            self._plan = None
            return ActionChunk(t, dt, np.tile(last, (self._spec.horizon, 1)), self._names)
        idx = np.clip(np.arange(i, i + self._spec.horizon), 0, len(self._plan) - 1)
        return ActionChunk(t, dt, self._plan[idx], self._names)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: Any) -> ScriptedPickPlacePolicy:
        """配置：{type: scripted_pick_place, object, target, limits: {lower_rad, upper_rad}, ...}。

        场景、运动学链和夹爪从仿真场景取（`ctx.extras["scene"]`），真机上没有场景，创建即报错。
        """
        from emb_core.errors import ConfigError

        scene = ctx.extras.get("scene")
        if scene is None or not hasattr(scene, "chain") or not hasattr(scene, "gripper"):
            raise ConfigError(
                "scripted_pick_place 需要带运动学链和夹爪信息的仿真场景（KinematicScene）"
            )
        params = dict(cfg)
        limits = params.pop("limits", None) or {}
        names = params.pop("action_names", None) or ctx.extras.get("action_names")
        if not names:
            raise ConfigError("scripted_pick_place 需要 action_names")
        n = len(names)
        lo = limits.get("lower_rad", [-math.pi] * n)
        hi = limits.get("upper_rad", [math.pi] * n)
        return cls(names, scene, scene.chain, scene.gripper, lo, hi, **params)
