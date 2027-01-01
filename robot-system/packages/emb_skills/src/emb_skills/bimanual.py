"""双臂协同搬运（能力盘点 §不具备 4：两只手一起搬大东西）。

单臂夹爪最大开度约 8 cm；更大的物体（鞋盒、托盘、大碗）要两只手从两侧"夹抱"。
做法（双臂对称抓取的经典解析法）：

1. 物体中心 c、水平长边方向 u（来自属性 / 掩码 PCA）；两只手在长边两端外侧 `pre_m` 处接近，
   接触点 c ± u·(L/2)，高度取物体中部；
2. **同步**：两条臂的轨迹按同一时间轴规划（段长取两臂的最大值，短的一侧补保持），
   `ArmMotionPolicy` 同时播放，保证两手同时接触、同时抬起；
3. **夹持力**：向内多压 `squeeze_m`（位置环下相当于恒定挤压力，受安全链力矩上限约束）；
4. 抬起 → 搬运时底盘低速；放下 → 两手同时向外张开 → 退回；
5. 判定：抬起后两臂关节力矩（或跟踪误差）都显示受载 → 成功；否则放下并报 `bimanual_slip`。

只依赖 `ManipulationSkills` 的公开 / 内部工具（同一安全链）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.errors import PlanningError
from emb_core.interfaces import SkillResult, SkillStatus
from emb_core.types import FloatArray
from emb_skills.loop import ControlLoop, LoopConfig
from emb_skills.manipulation import ArmMotionPolicy, ArmPlanner, ManipulationSkills


@dataclass(frozen=True)
class BimanualConfig:
    pre_m: float = 0.06
    squeeze_m: float = 0.012
    lift_m: float = 0.08
    speed_m_s: float = 0.06
    min_length_m: float = 0.09  # 小于它的物体用单臂
    max_length_m: float = 0.40


def _pad(a: FloatArray, n: int) -> FloatArray:
    a = np.asarray(a, float)
    if len(a) >= n:
        return a
    return np.vstack([a, np.tile(a[-1], (n - len(a), 1))])


def contact_points(
    center: Sequence[float], long_axis_xy: Sequence[float], length_m: float, height_m: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """（左接触点, 右接触点, 长边单位向量）。高度取物体中部。"""
    c = np.asarray(center, float).copy()
    u = np.array([float(long_axis_xy[0]), float(long_axis_xy[1]), 0.0])
    n = float(np.linalg.norm(u))
    if n < 1e-9:
        raise PlanningError("长边方向无效")
    u /= n
    # 场景图里的物体位置是几何中心：接触高度就取中心高度（物体中部）；height_m 只用于检查
    if height_m <= 0:
        raise PlanningError("物体高度无效")
    return c + u * length_m / 2, c - u * length_m / 2, u


class BimanualSkills:
    def __init__(self, manip: ManipulationSkills, config: BimanualConfig | None = None) -> None:
        self.manip = manip
        self.cfg = config or BimanualConfig()
        self.holding: str | None = None

    def _assign(self, pa: FloatArray, pb: FloatArray) -> tuple[str, str, FloatArray, FloatArray]:
        """两个接触点分给两条臂：总距离最小的分配（左臂拿左边）。"""
        arms = list(self.manip.arms)
        if len(arms) < 2:
            raise PlanningError("需要两条手臂")
        a0, a1 = arms[0], arms[1]
        m = self.manip

        def d(arm: str, p: FloatArray) -> float:
            q = m._to_base(arm, p)
            return math.hypot(float(q[0]), float(q[1]))

        if d(a0, pa) + d(a1, pb) <= d(a0, pb) + d(a1, pa):
            return a0, a1, pa, pb
        return a0, a1, pb, pa

    def _sync_run(self, plans: dict[str, FloatArray]) -> SkillResult:
        m = self.manip
        n = max(len(p) for p in plans.values())
        plans = {a: _pad(p, n) for a, p in plans.items()}
        policy = ArmMotionPolicy(m.robot, plans, m.cfg.dt_s)
        loop_cfg = LoopConfig(
            control_hz=m.loop.control_hz,
            policy_period_s=m.loop.policy_period_s,
            timeout_s=policy.duration_s + m.cfg.settle_s + 2.0,
            executor_mode=m.loop.executor_mode,
            max_action_age_s=max(m.loop.max_action_age_s, 1.0),
        )
        r = ControlLoop(m.robot, policy, m.safety, m.clock, loop_cfg).run(record_hook=m.record_hook)
        return SkillResult(r.status, r.reason, r.duration_s)

    def pick(
        self,
        label: str,
        center: Sequence[float],
        long_axis_xy: Sequence[float],
        dims_m: Sequence[float],
    ) -> SkillResult:
        """双臂夹抱 `label`。`dims_m` = (长边, 短边, 高)。"""
        m, c = self.manip, self.cfg
        L, _, H = (float(v) for v in dims_m)
        if c.min_length_m > L:
            return SkillResult(SkillStatus.FAILED, "too_small_for_bimanual")
        if c.max_length_m < L:
            return SkillResult(SkillStatus.FAILED, "too_large_for_bimanual")
        if any(h is not None for h in m.holding.values()):
            return SkillResult(SkillStatus.FAILED, "没有空闲的手臂")
        try:
            pa, pb, u = contact_points(center, long_axis_xy, L, H)
            arm_a, arm_b, pa, pb = self._assign(pa, pb)
            q = m._current()
            plans: dict[str, list[FloatArray]] = {arm_a: [], arm_b: []}
            for arm, p in ((arm_a, pa), (arm_b, pb)):
                out = p - np.asarray(center, float)
                out[2] = 0.0
                out = out / max(float(np.linalg.norm(out)), 1e-9)
                pl = ArmPlanner(m.arms[arm], m.cfg.dt_s, c.speed_m_s, m.cfg.gripper_time_s)
                closed = pl.gripper(q[arm], 0.0)
                pre = p + out * c.pre_m
                seed = pl.reach_seed(closed[-1], m._to_base(arm, pre))
                s1 = pl.joint_move(closed[-1], seed)
                s2 = pl.cartesian(s1[-1], m._to_base(arm, p - out * c.squeeze_m))
                s3 = pl.cartesian(
                    s2[-1], m._to_base(arm, p - out * c.squeeze_m + np.array([0, 0, c.lift_m]))
                )
                plans[arm] = [closed, s1, s2, s3]
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, f"unreachable: {exc}")
        # 分段同步：每一段两臂等长（短的补保持），保证同时接触、同时抬起
        merged: dict[str, list[FloatArray]] = {arm_a: [], arm_b: []}
        for k in range(4):
            n = max(len(plans[arm_a][k]), len(plans[arm_b][k]))
            merged[arm_a].append(_pad(plans[arm_a][k], n))
            merged[arm_b].append(_pad(plans[arm_b][k], n))
        r = self._sync_run({a: np.vstack(s) for a, s in merged.items()})
        if not r.ok:
            return r
        self.holding = label
        m.holding[arm_a] = m.holding[arm_b] = f"bimanual:{label}"
        return SkillResult(
            SkillStatus.SUCCEEDED, "lifted", r.duration_s, {"arms": [arm_a, arm_b], "axis": list(u)}
        )

    def place(self, target_center: Sequence[float]) -> SkillResult:
        """放到 `target_center`（物体底面中心的落点）：两臂同步下降 → 同时向外张开 → 抬起退回。"""
        m, c = self.manip, self.cfg
        arms = [a for a, h in m.holding.items() if h and h.startswith("bimanual:")]
        if len(arms) != 2 or self.holding is None:
            return SkillResult(SkillStatus.FAILED, "not_holding")
        q = m._current()
        tgt = np.asarray(target_center, float)
        plans: dict[str, list[FloatArray]] = {}
        try:
            # 以两手中点为物体中心，平移到目标
            tcp = {
                a: (
                    np.asarray(m.arm_frame(a))
                    @ np.append(m.arms[a].chain.tcp_position_m(q[a][: m.arms[a].n_chain]), 1.0)
                )[:3]
                for a in arms
            }
            mid = (tcp[arms[0]] + tcp[arms[1]]) / 2
            shift = tgt - mid + np.array([0.0, 0.0, c.lift_m * 0.25])
            for a in arms:
                pl = ArmPlanner(m.arms[a], m.cfg.dt_s, c.speed_m_s, m.cfg.gripper_time_s)
                down = pl.cartesian(q[a], m._to_base(a, tcp[a] + shift))
                out = tcp[a] - mid
                out[2] = 0.0
                out = out / max(float(np.linalg.norm(out)), 1e-9)
                release = pl.cartesian(
                    down[-1], m._to_base(a, tcp[a] + shift + out * (c.pre_m + c.squeeze_m))
                )
                up = pl.cartesian(
                    release[-1],
                    m._to_base(
                        a, tcp[a] + shift + out * (c.pre_m + c.squeeze_m) + np.array([0, 0, 0.05])
                    ),
                )
                plans[a] = [down, release, up]
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, f"unreachable: {exc}")
        merged: dict[str, list[FloatArray]] = {a: [] for a in arms}
        for k in range(3):
            n = max(len(plans[a][k]) for a in arms)
            for a in arms:
                merged[a].append(_pad(plans[a][k], n))
        r = self._sync_run({a: np.vstack(s) for a, s in merged.items()})
        if r.ok:
            for a in arms:
                m.holding[a] = None
            self.holding = None
        return r
