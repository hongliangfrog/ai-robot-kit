"""失败注入与恢复（sim-closed-loop-plan S5，方案 Q3）。

组成：
- `Perturbation`：执行中途的扰动（移动物体、降低摩擦 / 让抓取失效），在仿真场景上施加；
- `GraspFailureDetector`：规则型失败检测——夹爪闭合且已抬起一段时间，但物体高度没有随之上升 → 抓取失败；
- `RecoveringTask`：包装任意 `TaskEnv`，在 `check` 中施加扰动、运行检测；检测到失败时让本次试验以
  `grasp_failed` 结束并请求重试（最多 `max_attempts` 次，重试前重新 reset 策略，保留物体当前位置），
  最终结果写入 `recovery_attempts`，评测报告据此统计恢复成功率（report.deployment_metrics）。

检测器只读场景真值用于**仿真评测**；真机上换成基于感知或策略置信度的检测器，接口不变。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from emb_core.interfaces import Robot, SkillStatus
from emb_core.types import Observation
from emb_skills.loop import StepVerdict


@dataclass(frozen=True)
class Perturbation:
    """在 `at_s` 时刻施加一次扰动。

    - kind="move_object"：把物体水平平移 `offset_m`（模拟被人碰到）；
    - kind="drop_object"：如果物体正被夹持，强制释放（模拟打滑）。
    """

    kind: str
    at_s: float
    object: str = "cube"
    offset_m: tuple[float, float] = (0.03, 0.0)

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Perturbation:
        off = d.get("offset_m", (0.03, 0.0))
        return Perturbation(
            str(d["kind"]),
            float(d["at_s"]),
            str(d.get("object", "cube")),
            (float(off[0]), float(off[1])),
        )


def apply_perturbation(scene: Any, p: Perturbation) -> None:
    T = np.array(scene.object_pose(p.object))
    if p.kind == "move_object":
        T[0, 3] += p.offset_m[0]
        T[1, 3] += p.offset_m[1]
        scene.set_object_pose(p.object, T)
    elif p.kind == "drop_object":
        # set_object_pose 会解除附着；物体落到桌面高度
        T[2, 3] = getattr(scene, "table_z_m", T[2, 3])
        scene.set_object_pose(p.object, T)
    else:
        raise ValueError(f"未知扰动类型 {p.kind!r}")


class GraspFailureDetector:
    """夹爪闭合超过 `closed_for_s`、TCP 已抬起 ≥ `lift_m`，但物体高度上升 < `lift_m / 2` → 抓取失败。"""

    def __init__(
        self, gripper_index: int, gripper_spec: Any, lift_m: float = 0.03, closed_for_s: float = 0.6
    ) -> None:
        self._gi = int(gripper_index)
        self._g = gripper_spec
        self._lift = float(lift_m)
        self._closed_for = float(closed_for_s)
        self.reset()

    def reset(self) -> None:
        self._closed_since: float | None = None
        self._obj_z0: float | None = None
        self._tcp_z0: float | None = None

    def update(self, t_s: float, q: np.ndarray, tcp_z: float, obj_z: float) -> bool:
        closed = self._g.opening(float(q[self._gi])) < 0.2
        if not closed:
            self.reset()
            return False
        if self._closed_since is None:
            self._closed_since, self._obj_z0, self._tcp_z0 = t_s, obj_z, tcp_z
            return False
        if t_s - self._closed_since < self._closed_for:
            return False
        if self._obj_z0 is None or self._tcp_z0 is None:
            return False
        raised = tcp_z - self._tcp_z0 >= self._lift
        return raised and (obj_z - self._obj_z0) < self._lift / 2.0


class RecoveringTask:
    """给任务加上扰动和失败检测 + 重试。实现 `TaskEnv`。

    重试语义：检测到失败时本次 `check` 返回 FAILED(`grasp_failed`)；`EvalRunner` 看到 `should_retry()` 为真时
    调用 `begin_retry()`，在不重置场景的情况下重新运行控制循环（循环开始时会 reset 策略）。
    """

    def __init__(
        self,
        inner: Any,
        scene: Any,
        detector: GraspFailureDetector | None = None,
        perturbations: Sequence[Perturbation] = (),
        max_attempts: int = 3,
        arm: str = "main",
        object: str = "cube",
    ) -> None:
        self.name = f"recovering_{getattr(inner, 'name', 'task')}"
        self._inner = inner
        self._scene = scene
        self._detector = detector
        self._perturb = list(perturbations)
        self._max_attempts = int(max_attempts)
        self._arm = arm
        self._object = object
        self._attempts = 0
        self._applied: set[int] = set()
        self._last_failed_grasp = False

    def reset(self, robot: Robot, rng: np.random.Generator, params: Mapping[str, Any]) -> None:
        # 评测条件可以覆盖扰动列表（不同条件测不同扰动）；未给出时用构造时的默认列表
        inner_params = {k: v for k, v in params.items() if k != "perturbations"}
        if "perturbations" in params:
            self._perturb = [Perturbation.from_dict(p) for p in params["perturbations"] or []]
        self._inner.reset(robot, rng, inner_params)
        self._attempts = 1
        self._applied = set()
        self._last_failed_grasp = False
        if self._detector is not None:
            self._detector.reset()

    def begin_retry(self) -> None:
        """重试开始：计数 +1，检测器清零；不重置场景（物体停在失败后的位置）。"""
        self._attempts += 1
        self._last_failed_grasp = False
        if self._detector is not None:
            self._detector.reset()

    def should_retry(self, verdict_reason: str) -> bool:
        return verdict_reason == "grasp_failed" and self._attempts < self._max_attempts

    def augment(self, obs: Observation) -> Observation:
        out: Observation = self._inner.augment(obs)
        return out

    def check(self, obs: Observation, elapsed_s: float) -> StepVerdict | None:
        for i, p in enumerate(self._perturb):
            if i not in self._applied and elapsed_s >= p.at_s and self._attempts == 1:
                apply_perturbation(self._scene, p)
                self._applied.add(i)
        verdict: StepVerdict | None = self._inner.check(obs, elapsed_s)
        if verdict is not None:
            return verdict
        if self._detector is not None:
            q = np.asarray(obs.joint(self._arm).position_rad)
            chain = getattr(self._scene, "chain", None)
            if chain is not None:
                T_wb = np.asarray(self._scene.T_world_base(self._arm))
                tcp = (T_wb @ np.append(chain.tcp_position_m(q[: chain.num_joints]), 1.0))[:3]
                obj_z = float(np.asarray(self._scene.object_pose(self._object))[2, 3])
                if self._detector.update(obs.stamp_s, q, float(tcp[2]), obj_z):
                    self._last_failed_grasp = True
                    return StepVerdict(SkillStatus.FAILED, "grasp_failed")
        return None

    def trial_info(self) -> Mapping[str, Any]:
        info = dict(self._inner.trial_info())
        info["recovery_attempts"] = self._attempts - 1
        info["perturbations_applied"] = len(self._applied)
        return info
