"""任务执行（ADR-0021）：规划 → 编译成带恢复的行为树 → 执行；电量中断 → 回充 → 断点续做。

    mission = MissionAgent(agent, battery)
    r = mission.run("把红色方块放到碗里")          # 单条指令
    r = mission.run("收拾餐桌")                     # 长程任务（两个物体）

与 v1.1 的 `TaskExecutor` 相比：
- 每步失败有对应的恢复：抓空 → 重新感知后重试；导航失败 → 激光重定位后再导航；搬运中掉落 → 回去重新拿；
- 电量低于 `recharge_soc` 时在下一个节点前中断，回充电桩充到 `resume_soc`，再回到断点继续；
- 所有恢复都在执行记录（trace）里，可统计"恢复后成功率"和每种恢复的触发次数。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from emb_core.errors import PlanningError
from emb_core.interfaces import SkillResult, SkillStatus
from emb_task.behavior_tree import (
    Action,
    Blackboard,
    MissionResult,
    MissionRunner,
    Recoveries,
    Sequence_,
    plan_to_tree,
)
from emb_task.catalog import validate_plan


class _Fn:
    def __init__(self, name: str, fn: Any) -> None:
        self.name = name
        self._fn = fn

    def execute(self, args: Mapping[str, Any]) -> SkillResult:
        return self._fn(**dict(args))


@dataclass
class MissionAgent:
    agent: Any  # HumanoidAgent
    battery: Any = None  # SimBattery（或真机 BMS 适配），可选
    recharge_soc: float = 0.2
    resume_soc: float = 0.9
    charge_timeout_s: float = 600.0
    pick_attempts: int = 2
    stats: dict[str, int] = field(default_factory=dict)

    def _count(self, key: str) -> None:
        self.stats[key] = self.stats.get(key, 0) + 1
        self.agent.emit("recovery", name=key)

    # ---------------------------------------------------------------- 恢复技能

    def look_around(self) -> SkillResult:
        """抓取失败后的恢复：退后一点重新看（换视角），清掉该物体的旧观测。"""
        self._count("reperceive")
        a = self.agent
        for label in list({o.label for o in a.object_map.query()}):
            if label not in {h for h in a.manip.holding.values() if h}:
                a.object_map.forget(label)
        a.manip.stow()
        if a.base_move is not None:
            a.base_move.execute({"dx_m": -0.06, "dy_m": 0.0, "dyaw_rad": 0.0})
        seen = a.look_around(3)
        a.say(f"  恢复：重新感知，看到 {sorted({s[0] for s in seen})}")
        return SkillResult(SkillStatus.SUCCEEDED, "reperceived")

    def relocalize(self) -> SkillResult:
        self._count("relocalize")
        a = self.agent
        if a.localizer is None:
            return SkillResult(SkillStatus.FAILED, "no_localizer")
        ok = a.localizer.relocalize(list(a.places.values()) + [a.localizer.predicted()])
        a.say(f"  恢复：激光重定位 {'成功' if ok else '失败'}（得分 {a.localizer.last_score:.2f}）")
        return SkillResult(
            SkillStatus.SUCCEEDED if ok else SkillStatus.FAILED,
            "relocalized" if ok else "relocalize_failed",
        )

    def charge(self) -> SkillResult:
        """回充：导航到充电桩前 → 直线靠上 → 等到 resume_soc。"""
        self._count("recharge")
        a = self.agent
        b = self.battery
        a.say(f"电量 {b.soc() * 100:.0f}%，回去充电")
        # 拿着东西时先放回原地（简单策略：放到当前工作台上；这里用 release 保底）
        for arm, h in list(a.manip.holding.items()):
            if h:
                a.manip.release(arm)
        r = a.navigate("charger")
        if not r.ok:
            return r
        # 从停靠点靠上充电桩（充电触点）
        # 产业级清单 1.5：充电桩有 V 形标识时用激光闭环对准（±1 cm）；没有识别到就退回开环直线靠桩
        docked_closed_loop = False
        dock_ctl = getattr(a, "dock_controller", None)
        if dock_ctl is not None:

            def back_up() -> None:
                if a.base_move is not None:
                    a.base_move.execute({"dx_m": -0.15, "dy_m": 0.0, "dyaw_rad": 0.0})

            ok_d, why_d = dock_ctl.run(back_up=back_up)
            a.say(f"  充电桩对准：{'成功' if ok_d else '失败'}（{why_d}）")
            docked_closed_loop = ok_d
        dock = b.dock_xy
        p = a.navigator.pose()
        import math

        dist = math.hypot(dock[0] - p.x_m, dock[1] - p.y_m)
        if not docked_closed_loop and a.base_move is not None and dist > b.dock_radius * 0.5:
            a.base_move.execute({"dx_m": dist - 0.02, "dy_m": 0.0, "dyaw_rad": 0.0})
        clock = a.session.clock
        t0 = clock.now_s()
        while b.soc() < self.resume_soc and clock.now_s() - t0 < self.charge_timeout_s:
            if not b.charging:
                return SkillResult(SkillStatus.FAILED, "not_on_charger")
            clock.sleep_until_s(clock.now_s() + 1.0)
            a.session.robot.read_observation()  # 推进物理
        a.say(f"  充电完成：{b.soc() * 100:.0f}%，用时 {clock.now_s() - t0:.0f} s")
        if a.base_move is not None:
            a.base_move.execute({"dx_m": -0.3, "dy_m": 0.0, "dyaw_rad": 0.0})
        return SkillResult(SkillStatus.SUCCEEDED, "charged")

    # ---------------------------------------------------------------- 执行

    def _skills(self) -> dict[str, Any]:
        a = self.agent
        return {
            "navigate_to": _Fn("navigate_to", lambda target: a.navigate(target)),
            "pick": _Fn("pick", lambda object: a.pick(object)),
            "place": _Fn("place", lambda location: a.place(location)),
            "go_home": _Fn("go_home", lambda: a.navigate("home")),
            "look_around": _Fn("look_around", self.look_around),
            "relocalize": _Fn("relocalize", self.relocalize),
            "charge": _Fn("charge", self.charge),
        }

    def _interrupts(self, bb: Blackboard) -> str:
        if self.battery is not None and self.battery.soc() < self.recharge_soc:
            return f"low_battery: {self.battery.soc():.2f}"
        return ""

    def run(self, instruction: str) -> MissionResult:
        a = self.agent
        catalog = a.executor._catalog  # 与 TaskExecutor 共用技能目录和规划器
        planner = a.executor._planner
        state = {"holding": next((h for h in a.manip.holding.values() if h), None)}
        a.say(f"指令：{instruction}")
        try:
            plan = planner.plan(instruction, {"state": state})
            validate_plan(plan, catalog, state)
        except PlanningError as exc:
            a.say(f"  规划失败：{exc}")
            return MissionResult(
                False,
                f"planning_failed: {exc}",
                status=None,  # type: ignore[arg-type]
                interrupts=[],
                trace=[],
            )
        a.say(
            "  计划："
            + " → ".join(
                f"{s.skill}({', '.join(str(v) for v in s.args.values())})" for s in plan.steps
            )
        )
        a.emit(
            "mission",
            phase="start",
            instruction=instruction,
            plan=[{"skill": s.skill, "args": dict(s.args)} for s in plan.steps],
        )
        skills = self._skills()

        def still_holding(_: Blackboard) -> bool:
            arm = next((k for k, h in a.manip.holding.items() if h), None)
            ok = arm is not None and a.manip.still_holding(arm)
            if not ok:
                self._count("drop_detected")
                if arm is not None:
                    a.manip.holding[arm] = None
                a.say("  检测到手里的物体掉了，回去重新拿")
            return ok

        tree = plan_to_tree(
            plan,
            skills,
            Recoveries(still_holding=still_holding, pick_attempts=self.pick_attempts),
            interrupts=self._interrupts if self.battery is not None else None,
        )
        runner = MissionRunner(
            {"low_battery": lambda bb: Sequence_("recharge", [Action(skills, "charge")])}
        )
        res = runner.run(tree, Blackboard(state=dict(state)))
        a.say(
            f"  结果：{'完成' if res.success else '失败'}（{res.reason}），中断 {len(res.interrupts)} 次，"
            f"墙钟 {res.duration_s:.1f} s"
        )
        a.emit(
            "mission",
            phase="end",
            instruction=instruction,
            success=res.success,
            reason=res.reason,
            interrupts=list(res.interrupts),
            recoveries=dict(self.stats),
        )
        if a.telemetry is not None:
            a.telemetry.flush()
        return res
