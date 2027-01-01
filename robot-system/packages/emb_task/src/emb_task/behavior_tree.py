"""行为树执行（ADR-0021）：替代线性 `TaskExecutor`，支持重试、回退、条件检查、中断与恢复。

节点语义与 BehaviorTree.CPP / py_trees 一致（同步 tick 版本，技能本身是阻塞执行的）：

- `Action(skill, args)`：调用技能，SUCCEEDED → SUCCESS，其他 → FAILURE（原因写入黑板）；
- `Condition(fn)`：检查黑板 / 世界状态；
- `Sequence`：依次执行，任一失败即失败；`Fallback`：依次尝试，任一成功即成功；
- `Retry(child, n)`：失败时重试最多 n 次（可在两次之间执行 `between` 恢复子树，如"重新感知"）；
- `Guard(cond, child)`：执行前检查条件（如电量、急停未锁存），不满足则失败并给出原因；
- 中断：每次 tick 前检查 `interrupts`（低电量、人工叫停），触发时当前树中止，返回 `INTERRUPTED`，
  上层（`MissionRunner`）执行对应的处理子树（如回充）后从断点继续。

计划 → 行为树：`plan_to_tree(plan, recoveries)` 把规划器的线性计划编译成带恢复的树：
每个 `pick` 包成 `Retry(pick, between=重新感知)`，每个 `navigate_to` 包成 `Fallback(导航, 重定位后再导航)`，
`place` 前加 `Condition(仍然拿着)`，失败时回退到"重新去拿"。
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from emb_core.interfaces import Plan, SkillResult, SkillStatus
from emb_core.log import get_logger

_log = get_logger(__name__)


class Status(enum.Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    INTERRUPTED = "interrupted"


@dataclass
class Blackboard:
    """行为树共享状态：符号状态（holding / at）、最近一次失败原因、执行记录。"""

    state: dict[str, Any] = field(default_factory=dict)
    last_failure: str = ""
    trace: list[tuple[str, str, str, float]] = field(
        default_factory=list
    )  # (节点, 结果, 原因, 用时)
    interrupt: str = ""


class Node:
    name: str = "node"

    def tick(self, bb: Blackboard) -> Status:  # pragma: no cover - 接口
        raise NotImplementedError


class Action(Node):
    def __init__(
        self,
        skills: Mapping[str, Any],
        skill: str,
        args: Mapping[str, Any] | None = None,
        effects: Callable[[Blackboard, SkillResult], None] | None = None,
    ) -> None:
        self._skills = skills
        self.skill = skill
        self.args = dict(args or {})
        self._effects = effects
        self.name = f"{skill}({', '.join(str(v) for v in self.args.values())})"
        self.last_result: SkillResult | None = None

    def tick(self, bb: Blackboard) -> Status:
        t0 = time.perf_counter()
        sk = self._skills.get(self.skill)
        if sk is None:
            bb.last_failure = f"skill_not_implemented: {self.skill}"
            bb.trace.append((self.name, "failure", bb.last_failure, 0.0))
            return Status.FAILURE
        r: SkillResult = sk.execute(self.args)
        self.last_result = r
        dt = time.perf_counter() - t0
        if r.ok:
            if self._effects is not None:
                self._effects(bb, r)
            bb.trace.append((self.name, "success", r.reason, dt))
            return Status.SUCCESS
        bb.last_failure = f"{self.skill}: {r.reason}"
        bb.trace.append((self.name, "failure", r.reason, dt))
        if r.status is SkillStatus.ABORTED:
            bb.interrupt = bb.interrupt or f"aborted: {r.reason}"  # 安全停止：不重试，整棵树中止
        return Status.FAILURE


class Condition(Node):
    def __init__(self, name: str, fn: Callable[[Blackboard], bool], reason: str = "") -> None:
        self.name = name
        self._fn = fn
        self._reason = reason or f"condition_failed: {name}"

    def tick(self, bb: Blackboard) -> Status:
        ok = bool(self._fn(bb))
        if not ok:
            bb.last_failure = self._reason
        bb.trace.append(
            (self.name, "success" if ok else "failure", "" if ok else self._reason, 0.0)
        )
        return Status.SUCCESS if ok else Status.FAILURE


class _Composite(Node):
    def __init__(
        self,
        name: str,
        children: Sequence[Node],
        interrupts: Callable[[Blackboard], str] | None = None,
    ) -> None:
        self.name = name
        self.children = list(children)
        self._interrupts = interrupts

    def _check(self, bb: Blackboard) -> bool:
        if bb.interrupt:
            return True
        if self._interrupts is not None:
            why = self._interrupts(bb)
            if why:
                bb.interrupt = why
                return True
        return False


class Sequence_(_Composite):
    """依次执行；任一失败即失败。每个子节点前检查中断。

    中断后续做：`cursor` 退回到**最近的 resume_point 子节点**（例如导航步），而不是原地继续——
    中断处理（回充）会把机器人带走，必须先回到工作地点再接着干。
    """

    def __init__(
        self,
        name: str,
        children: Sequence[Node],
        interrupts: Callable[[Blackboard], str] | None = None,
        start: int = 0,
        resume_points: Sequence[int] = (),
    ) -> None:
        super().__init__(name, children, interrupts)
        self.cursor = start
        self.resume_points = sorted(set(resume_points))

    def rewind(self) -> None:
        """把游标退到不晚于当前位置的最近续做点。"""
        earlier = [i for i in self.resume_points if i <= self.cursor]
        if earlier:
            self.cursor = earlier[-1]

    def tick(self, bb: Blackboard) -> Status:
        while self.cursor < len(self.children):
            if self._check(bb):
                return Status.INTERRUPTED
            st = self.children[self.cursor].tick(bb)
            if st is Status.INTERRUPTED or bb.interrupt:
                return Status.INTERRUPTED
            if st is Status.FAILURE:
                return Status.FAILURE
            self.cursor += 1
        return Status.SUCCESS


class Fallback(_Composite):
    """依次尝试；任一成功即成功。"""

    def tick(self, bb: Blackboard) -> Status:
        for ch in self.children:
            if self._check(bb):
                return Status.INTERRUPTED
            st = ch.tick(bb)
            if st is not Status.FAILURE:
                return st
        return Status.FAILURE


class Retry(Node):
    def __init__(self, child: Node, attempts: int, between: Node | None = None) -> None:
        self.child = child
        self.attempts = int(attempts)
        self.between = between
        self.name = f"retry×{attempts}({child.name})"
        self.used = 0

    def tick(self, bb: Blackboard) -> Status:
        for k in range(self.attempts + 1):
            self.used = k
            st = self.child.tick(bb)
            if st is not Status.FAILURE or bb.interrupt:
                return st
            if k < self.attempts and self.between is not None:
                _log.info(
                    "重试前恢复",
                    extra={"fields": {"node": self.child.name, "reason": bb.last_failure}},
                )
                if self.between.tick(bb) is Status.INTERRUPTED:
                    return Status.INTERRUPTED
        return Status.FAILURE


class Guard(Node):
    def __init__(self, cond: Condition, child: Node) -> None:
        self.cond = cond
        self.child = child
        self.name = f"guard[{cond.name}]({child.name})"

    def tick(self, bb: Blackboard) -> Status:
        st = self.cond.tick(bb)
        if st is not Status.SUCCESS:
            return st
        return self.child.tick(bb)


# ---------------------------------------------------------------- 计划 → 行为树


@dataclass
class Recoveries:
    """编译计划时插入的恢复动作（都是技能名，由上层提供实现）。"""

    reperceive: str | None = "look_around"  # pick 重试之间：重新感知（可能靠近 / 换角度）
    relocalize: str | None = "relocalize"  # 导航失败后：重定位再导航
    still_holding: Callable[[Blackboard], bool] | None = None  # place 前：手里还有没有东西
    pick_attempts: int = 2
    nav_attempts: int = 1


def plan_to_tree(
    plan: Plan,
    skills: Mapping[str, Any],
    rec: Recoveries,
    effects: Mapping[str, Callable[[Blackboard, SkillResult], None]] | None = None,
    interrupts: Callable[[Blackboard], str] | None = None,
) -> Sequence_:
    """把线性计划编译成带恢复的行为树。

    - navigate_to(x)：Fallback[ 导航, Sequence[重定位, 导航] ]
    - pick(o)：Retry(pick, between=重新感知)
    - place(l)：Fallback[ Sequence[仍拿着?, 放置], Sequence[回去重新拿 ..., 放置] ]
      "回去重新拿"= 计划中该物体最近一次的 navigate_to + pick（掉落后恢复）。
    """
    eff = dict(effects or {})
    nodes: list[Node] = []
    resume: list[int] = []
    last_nav_before_pick: dict[str, str] = {}
    last_nav: str | None = None
    for step in plan.steps:
        a = dict(step.args)
        act = Action(skills, step.skill, a, eff.get(step.skill))
        if step.skill == "navigate_to":
            last_nav = str(a.get("target"))
            resume.append(len(nodes))
            if rec.relocalize and rec.nav_attempts > 0:
                node: Node = Fallback(
                    f"nav[{last_nav}]",
                    [
                        act,
                        Sequence_(
                            f"reloc+nav[{last_nav}]",
                            [Action(skills, rec.relocalize), Action(skills, "navigate_to", a)],
                        ),
                    ],
                )
            else:
                node = act
        elif step.skill == "pick":
            obj = str(a.get("object"))
            if last_nav is not None:
                last_nav_before_pick[obj] = last_nav
            between = Action(skills, rec.reperceive) if rec.reperceive else None
            node = Retry(act, rec.pick_attempts, between)
        elif step.skill == "place":
            held = (
                str(plan.steps[[s.skill for s in plan.steps].index("pick")].args.get("object"))
                if any(s.skill == "pick" for s in plan.steps)
                else None
            )
            if rec.still_holding is not None and held is not None:
                redo: list[Node] = []
                if held in last_nav_before_pick:
                    redo.append(
                        Action(skills, "navigate_to", {"target": last_nav_before_pick[held]})
                    )
                redo.append(
                    Retry(
                        Action(skills, "pick", {"object": held}, eff.get("pick")),
                        rec.pick_attempts,
                        Action(skills, rec.reperceive) if rec.reperceive else None,
                    )
                )
                if last_nav is not None:
                    redo.append(Action(skills, "navigate_to", {"target": last_nav}))
                redo.append(Action(skills, "place", a, eff.get("place")))
                node = Fallback(
                    f"place[{a.get('location')}]",
                    [
                        Sequence_(
                            "place_if_holding",
                            [
                                Condition("still_holding", rec.still_holding, "dropped_in_transit"),
                                act,
                            ],
                        ),
                        Sequence_("recover_dropped", redo),
                    ],
                )
            else:
                node = act
        else:
            node = act
        nodes.append(node)
    return Sequence_(f"mission[{plan.instruction}]", nodes, interrupts, resume_points=resume)


@dataclass
class MissionResult:
    success: bool
    reason: str
    status: Status
    interrupts: list[str] = field(default_factory=list)
    trace: list[tuple[str, str, str, float]] = field(default_factory=list)
    duration_s: float = 0.0


class MissionRunner:
    """执行编译好的树；中断时运行处理子树（如回充），然后从断点继续（最多 `max_resumes` 次）。"""

    def __init__(
        self, handlers: Mapping[str, Callable[[Blackboard], Node]], max_resumes: int = 3
    ) -> None:
        self.handlers = dict(handlers)
        self.max_resumes = int(max_resumes)

    def run(self, tree: Sequence_, bb: Blackboard) -> MissionResult:
        t0 = time.perf_counter()
        interrupts: list[str] = []
        for _ in range(self.max_resumes + 1):
            st = tree.tick(bb)
            if st is not Status.INTERRUPTED:
                break
            why = bb.interrupt
            interrupts.append(why)
            key = why.split(":", 1)[0]
            handler = self.handlers.get(key)
            if handler is None:
                break  # 不可恢复的中断（安全停止等）
            bb.interrupt = ""
            hst = handler(bb).tick(bb)
            bb.interrupt = ""
            tree.rewind()
            if hst is not Status.SUCCESS:
                bb.last_failure = f"interrupt_handler_failed: {why}"
                st = Status.FAILURE
                break
        ok = st is Status.SUCCESS
        reason = "completed" if ok else (bb.interrupt or bb.last_failure or st.value)
        return MissionResult(ok, reason, st, interrupts, list(bb.trace), time.perf_counter() - t0)
