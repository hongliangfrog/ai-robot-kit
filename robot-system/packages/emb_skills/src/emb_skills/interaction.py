"""与环境交互的技能（能力盘点 §不具备 4：开门、开抽屉、按按钮）。

建在 `ManipulationSkills` 之上（同一套 IK、安全链、控制循环），不绕过安全：

- `open_part(part, target)`：抽屉 / 柜门。接近把手 → 闭合夹爪 → 沿 `articulated.open_path` 路点拉 →
  松开 → 退回。执行中用本体感觉检测"拉不动"（实测 TCP 与指令路点偏差连续超限 → 停止、松手、报 `stalled`），
  不硬拉。关门 = `target=0`；
- `press(point, normal)`：按按钮 / 开关。夹爪闭合成"指尖"，沿按钮法向接近 → 压入 `depth_m` → 保持 → 退回；
  压入段慢速（`press_speed_m_s`），力矩上限由安全链保证；
- 两者都返回 `SkillResult`，失败原因是错误码可识别的短语（`stalled` / `unreachable` / `press_failed`）。

场景图（`SceneGraph.articulated`）记录部件当前开度；成功后更新，便于"关上抽屉"。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from emb_core.errors import PlanningError
from emb_core.interfaces import SkillResult, SkillStatus
from emb_core.types import FloatArray, Observation
from emb_skills.articulated import (
    Articulated,
    OpenConfig,
    StallDetector,
    approach_points,
    open_path,
)
from emb_skills.manipulation import ArmPlanner, ManipulationSkills


@dataclass(frozen=True)
class PressConfig:
    approach_m: float = 0.06
    depth_m: float = 0.012
    press_speed_m_s: float = 0.03
    hold_s: float = 0.4


class InteractionSkills:
    def __init__(
        self,
        manip: ManipulationSkills,
        open_cfg: OpenConfig | None = None,
        press_cfg: PressConfig | None = None,
    ) -> None:
        self.manip = manip
        self.open_cfg = open_cfg or OpenConfig()
        self.press_cfg = press_cfg or PressConfig()

    # ---------------------------------------------------------------- 工具

    def _free_arm(self, p_world: FloatArray) -> str:
        return self.manip.choose_arm(np.asarray(p_world, float), free_only=True)

    def _tcp_world(self, arm: str, obs: Observation) -> FloatArray:
        m = self.manip.arms[arm]
        q = np.asarray(obs.joint(arm).position_rad, float)[: m.n_chain]
        p_base = m.chain.tcp_position_m(q)
        T = np.asarray(self.manip.arm_frame(arm))
        out: FloatArray = (T @ np.append(p_base, 1.0))[:3]
        return out

    # ---------------------------------------------------------------- 可动部件

    def open_part(self, part: Articulated, target: float | None = None) -> SkillResult:
        """把 `part` 拉 / 推到 `target` 开度（默认全开）。"""
        m = self.manip
        target = part.max_open if target is None else float(target)
        try:
            pre, handle = approach_points(part, self.open_cfg)
            arm = self._free_arm(handle)
            path = open_path(part, target, self.open_cfg)
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, f"unreachable: {exc}")
        c = m.cfg
        pl = ArmPlanner(m.arms[arm], c.dt_s, min(c.max_speed_m_s, 0.08), c.gripper_time_s)
        q0 = m._current()[arm]
        try:
            open_q = pl.gripper(q0, 1.0)
            seed = pl.reach_seed(open_q[-1], m._to_base(arm, pre))
            s1 = pl.joint_move(open_q[-1], seed)
            s2 = pl.cartesian(s1[-1], m._to_base(arm, handle))
            s3 = pl.gripper(s2[-1], 0.0)
            segs = [open_q, s1, s2, s3]
            commanded: list[FloatArray] = []
            q = s3[-1]
            for p in path[1:]:
                seg = pl.cartesian(q, m._to_base(arm, p))
                segs.append(seg)
                commanded += [np.asarray(p, float)] * len(seg)
                q = seg[-1]
            release = pl.gripper(q, 1.0)
            back_dir = pre - handle
            retreat = pl.cartesian(release[-1], m._to_base(arm, path[-1] + back_dir))
            segs += [release, retreat]
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, f"unreachable: {exc}", info={"arm": arm})
        n_before_pull = sum(len(s) for s in segs[:4])
        stall = StallDetector(self.open_cfg)
        state: dict[str, Any] = {"t0": None, "stalled": False}

        def check(obs: Observation) -> bool:
            return not state["stalled"]

        # 执行拉动段时比较指令与实测：借用 record_hook 读每个控制周期的观测（不改控制循环）。
        # 控制周期与轨迹步长不一定相同，按经过时间换算成轨迹行号。
        old_hook = m.record_hook

        def hook(obs: Observation, sent: Any) -> None:
            if old_hook is not None:
                old_hook(obs, sent)
            if state["t0"] is None:
                state["t0"] = obs.stamp_s
            k = int(round((obs.stamp_s - state["t0"]) / c.dt_s)) - n_before_pull
            if 0 <= k < len(commanded) and stall.update(commanded[k], self._tcp_world(arm, obs)):
                state["stalled"] = True

        m.record_hook = hook
        try:
            r = m._run(arm, segs, check, abort=lambda: "stalled" if state["stalled"] else "")
        finally:
            m.record_hook = old_hook
        if state["stalled"] or (not r.ok and r.reason in ("check_failed", "stalled")):
            m.release(arm)
            return SkillResult(
                SkillStatus.FAILED, f"stalled: {part.id}", r.duration_s, {"arm": arm}
            )
        if r.ok:
            part.opening = float(np.clip(target, 0.0, part.max_open))
        return r

    def close_part(self, part: Articulated) -> SkillResult:
        return self.open_part(part, 0.0)

    # ---------------------------------------------------------------- 按按钮

    def press(
        self, point_world: Sequence[float], normal: Sequence[float] = (0.0, 0.0, 1.0)
    ) -> SkillResult:
        """按压 `point_world`；`normal` 为按钮表面朝外的法向（顶面按钮 = 竖直向上）。"""
        m = self.manip
        c, pc = m.cfg, self.press_cfg
        p = np.asarray(point_world, float)
        nrm = np.asarray(normal, float)
        nrm = nrm / max(float(np.linalg.norm(nrm)), 1e-9)
        try:
            arm = self._free_arm(p)
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, str(exc))
        pl_fast = ArmPlanner(m.arms[arm], c.dt_s, c.max_speed_m_s, c.gripper_time_s)
        pl_slow = ArmPlanner(m.arms[arm], c.dt_s, pc.press_speed_m_s, c.gripper_time_s)
        q0 = m._current()[arm]
        try:
            closed = pl_fast.gripper(q0, 0.0)  # 夹爪闭合当"指尖"
            above = p + nrm * pc.approach_m
            seed = pl_fast.reach_seed(closed[-1], m._to_base(arm, above))
            s1 = pl_fast.joint_move(closed[-1], seed)
            s2 = pl_slow.cartesian(s1[-1], m._to_base(arm, p - nrm * pc.depth_m))
            hold = np.tile(s2[-1], (max(1, int(pc.hold_s / c.dt_s)), 1))
            s3 = pl_slow.cartesian(hold[-1], m._to_base(arm, above))
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, f"unreachable: {exc}", info={"arm": arm})
        r = m._run(arm, [closed, s1, s2, hold, s3])
        if not r.ok and r.status is not SkillStatus.ABORTED:
            return SkillResult(
                SkillStatus.FAILED, f"press_failed: {r.reason}", r.duration_s, {"arm": arm}
            )
        return r
