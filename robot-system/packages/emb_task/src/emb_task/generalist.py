"""通用任务编译器（ADR-0023）：意图 + 世界模型 → 落地 → 参数化技能计划（或追问）。

以前的规划是"句式 → 固定技能序列 + 固定参数枚举"（只认 cube / cup / bowl / table / counter）。
现在技能按**实例和支撑面**参数化：

    pick_object(object_id)          抓取场景图中的任意实例（位置来自世界模型，而不是类别名）
    place_on(surface, near?)        放到任意支撑面上的空位（`near` = 另一个实例 id，例如"放进碗里"）
    navigate_to(target)             去命名地点（支撑面的操作点也是地点）
    look_at(surface)                去某个台面前观察，刷新世界模型
    go_home()

编译规则（确定性、可测）：
- 目标是**容器类物体**（碗、盒子、篮子……）→ `place_on(容器所在台面, near=容器 id)`；
- 目标是**支撑面** → `place_on(surface)`；
- 目标是**地点**（沙发、待命点……）且动词是 fetch → 拿到该地点（默认 home）；
- 物体不在世界模型里 → 先 `look_at` 可能的台面（按"常识先验"排序）再抓（执行时重新落地）；
- 数量 -1 / n → 展开成多轮取放；
- 指代歧义 / 找不到 → 返回 `Clarification`，**不猜**。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from emb_core.errors import PlanningError
from emb_core.interfaces import Plan, PlanStep
from emb_task.grounding import Grounding, Reference, ground, parse_reference
from emb_task.intent import Clarification, Intent, options_from_candidates


@dataclass(frozen=True)
class Vocabulary:
    """说法 → 规范名。由配置（configs/task/generalist.yaml）提供，可随场所扩展。"""

    categories: Mapping[str, str]  # "杯子" → cup，"马克杯" → mug ...
    surfaces: Mapping[str, str]  # "餐桌" → table ...
    places: Mapping[str, str]  # "沙发" → sofa，"待命点" → home ...
    containers: frozenset[str] = frozenset()  # 可以"放进去"的类别：bowl、box、basket ...
    category_zh: Mapping[str, str] = field(default_factory=dict)
    # 常识先验：某类物体常在哪些台面（找东西时的搜索顺序），"*" 为默认
    likely_surfaces: Mapping[str, Sequence[str]] = field(default_factory=dict)
    # 归位表：tidy 时每类物体放到哪（支撑面 id 或 "container:<类别>"）
    home_of: Mapping[str, str] = field(default_factory=dict)
    # 执行前确认规则（emb_task.confirmation.ConfirmConfig.from_dict），None = 默认规则
    confirm: Mapping[str, Any] | None = None

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Vocabulary:
        return Vocabulary(
            categories=dict(d.get("categories") or {}),
            surfaces=dict(d.get("surfaces") or {}),
            places=dict(d.get("places") or {}),
            containers=frozenset(d.get("containers") or ()),
            category_zh=dict(d.get("category_zh") or {}),
            likely_surfaces={k: list(v) for k, v in dict(d.get("likely_surfaces") or {}).items()},
            home_of=dict(d.get("home_of") or {}),
            confirm=dict(d["confirm"]) if d.get("confirm") else None,
        )


@dataclass
class Compiled:
    plan: Plan | None = None
    clarification: Clarification | None = None
    notes: list[str] = field(default_factory=list)  # 给用户的说明（"先去餐桌看看"）
    bindings: dict[str, str] = field(default_factory=dict)  # 指代 → 实例 id


class GeneralistCompiler:
    """把意图编译成计划。`scene()` 返回场景图快照（grounding 需要的字典列表）与支撑面信息。"""

    def __init__(
        self, vocab: Vocabulary, surface_place: Mapping[str, str], default_fetch_place: str = "home"
    ):
        self.vocab = vocab
        self.surface_place = dict(surface_place)  # 支撑面 id → 操作地点
        # 搜索顺序提供者：类别 → 台面列表（长期记忆接入后设置；None = 用词表里的常识先验）
        self.search_order: Callable[[str | None], list[str]] | None = None
        self.default_fetch_place = default_fetch_place
        # 可交互部件（抽屉 / 门 / 按钮）：id → {"kind", "names", "place", "opening", "max_open"}；由上层提供
        self.parts: Callable[[], Mapping[str, Mapping[str, Any]]] | None = None
        # 大件（需要双臂）的水平长边阈值：超过单臂夹爪行程时编译成 pick_bimanual / place_bimanual
        self.bimanual_min_m = 0.085

    # ------------------------------------------------------------ 可交互部件

    def _match_part(
        self, phrase: str, kinds: Sequence[str]
    ) -> tuple[str | None, Clarification | None]:
        parts = dict(self.parts() if self.parts is not None else {})
        p = phrase.strip()
        hits = [
            pid
            for pid, d in parts.items()
            if str(d.get("kind")) in kinds
            and (p == pid or any(n and (n in p or p in n) for n in d.get("names", ())))
        ]
        if len(hits) == 1:
            return hits[0], None
        if not hits:
            raise PlanningError(f"找不到“{phrase}”")
        opts = [{"label": str((parts[h].get("names") or [h])[0]), "value": h} for h in hits]
        return None, Clarification(f"是哪一个{p}？", opts, "object")

    def _compile_part(self, intent: Intent) -> Compiled:
        out = Compiled()
        kinds = ("button",) if intent.verb == "press" else ("drawer", "door")
        pid, clar = self._match_part(intent.object, kinds)
        if clar is not None:
            out.clarification = clar
            return out
        assert pid is not None
        d = dict((self.parts() if self.parts else {})[pid])
        steps: list[PlanStep] = []
        if d.get("place"):
            steps.append(PlanStep("navigate_to", {"target": str(d["place"])}))
        if intent.verb == "press":
            steps.append(PlanStep("press_button", {"part_id": pid}))
        else:
            opening, max_open = float(d.get("opening", 0.0)), float(d.get("max_open", 1.0))
            target = max_open if intent.verb == "open" else 0.0
            if abs(opening - target) < 1e-3:
                out.notes.append("已经是" + ("开着的" if intent.verb == "open" else "关着的"))
            steps.append(PlanStep("open_part", {"part_id": pid, "target": target}))
        out.plan = Plan(intent.raw, tuple(steps))
        out.bindings[intent.object] = pid
        return out

    # ------------------------------------------------------------ 指代

    def reference(self, phrase: str) -> Reference:
        return parse_reference(phrase, self.vocab.categories, self.vocab.surfaces)

    def _ground_object(
        self,
        phrase: str,
        objects: Sequence[Mapping[str, Any]],
        robot: tuple[float, float, float] | None,
        exclude: set[str],
    ) -> tuple[Reference, Grounding]:
        ref = self.reference(phrase)
        if ref.is_empty and phrase and phrase not in ("它", "那个", "这个", "东西"):
            # 说了一个我们不认识的词（"遥控器"）：当作类别名直接匹配（开放词汇打标签器可能给出了这个名字）
            ref = Reference(phrase, category=phrase)
        pool = [o for o in objects if o["id"] not in exclude]
        return ref, ground(ref, pool, robot)

    def _target(
        self,
        phrase: str,
        objects: Sequence[Mapping[str, Any]],
        robot: tuple[float, float, float] | None,
    ) -> tuple[str, str | None, Clarification | None]:
        """目标 → ("surface", id) / ("container", 实例 id) / ("place", 地点)。"""
        p = phrase.strip()
        ref = self.reference(p)
        # 优先级：容器（"碗里"）> 支撑面（"餐桌上"，可以放东西）> 地点（"沙发"，只能去 / 交给人）
        if not (ref.category and ref.category in self.vocab.containers) and not ref.surface:
            for k in sorted(self.vocab.places, key=len, reverse=True):
                if k and k in p:
                    return "place", self.vocab.places[k], None
        if ref.category and ref.category in self.vocab.containers:
            g = ground(ref, objects, robot)
            if g.status == "ok":
                return "container", g.object_id, None
            if g.status == "ambiguous":
                return (
                    "container",
                    None,
                    Clarification(
                        g.question.replace("符合的", "容器"),
                        options_from_candidates(g.candidates),
                        "target",
                    ),
                )
            return (
                "container",
                None,
                Clarification(
                    f"没有看到{p}。要放到哪个台面上？", self._surface_options(), "target"
                ),
            )
        if ref.surface:
            return "surface", ref.surface, None
        raise PlanningError(f"不知道“{phrase}”是哪里")

    def _surface_options(self) -> list[dict[str, str]]:
        inv: dict[str, str] = {}
        for k, v in self.vocab.surfaces.items():
            inv.setdefault(v, k)
        return [{"label": name, "value": name} for sid, name in inv.items()]

    # ------------------------------------------------------------ 计划片段

    def _is_large(self, obj: Mapping[str, Any]) -> bool:
        dims = obj.get("dims_m")
        # dims_m = (水平长边, 水平短边, 高)：短边也超过单臂夹爪行程 → 只能双臂夹抱
        return bool(dims) and len(dims) >= 2 and float(dims[1]) > self.bimanual_min_m

    def _pick_steps(self, oid: str, obj: Mapping[str, Any]) -> list[PlanStep]:
        place = self.surface_place.get(str(obj.get("surface") or ""), "")
        steps = [PlanStep("navigate_to", {"target": place})] if place else []
        skill = "pick_bimanual" if self._is_large(obj) else "pick_object"
        return steps + [PlanStep(skill, {"object_id": oid})]

    def _place_steps(
        self, kind: str, value: str, objects: Sequence[Mapping[str, Any]]
    ) -> list[PlanStep]:
        if kind == "container":
            c = next(o for o in objects if o["id"] == value)
            sid = str(c.get("surface") or "")
            if not sid:
                raise PlanningError("容器不在任何台面上")
            return [
                PlanStep("navigate_to", {"target": self.surface_place[sid]}),
                PlanStep("place_on", {"surface": sid, "near": value}),
            ]
        if kind == "surface":
            return [
                PlanStep("navigate_to", {"target": self.surface_place[value]}),
                PlanStep("place_on", {"surface": value}),
            ]
        # 地点：放在该地点附近的台面；没有台面则交给用户（handover：停在地点、张开夹爪由 place_on 处理）
        return [PlanStep("navigate_to", {"target": value}), PlanStep("handover", {})]

    def _search_steps(self, ref: Reference) -> list[PlanStep]:
        if self.search_order is not None:
            # 长期记忆（emb_mapping.memory）学到的搜索顺序优先；没有数据时它自己回退到常识表
            order = [s for s in self.search_order(ref.category) if s in self.surface_place]
            if ref.surface:
                order = [ref.surface]
            if order:
                return [PlanStep("look_at", {"surface": s}) for s in order]
        order = list(
            self.vocab.likely_surfaces.get(
                ref.category or "*", self.vocab.likely_surfaces.get("*", [])
            )
        )
        if ref.surface:
            order = [ref.surface]
        return [PlanStep("look_at", {"surface": s}) for s in order if s in self.surface_place]

    # ------------------------------------------------------------ 编译

    def compile(
        self,
        intent: Intent,
        objects: Sequence[Mapping[str, Any]],
        robot: tuple[float, float, float] | None = None,
        holding: str | None = None,
        searched: bool = False,
    ) -> Compiled:
        """`objects` 为场景图快照；`holding` 为手里物体 id；`searched` = 已经搜索过（避免反复搜索）。"""
        v = intent.verb
        out = Compiled()
        if v == "stop":
            raise PlanningError("停止请用急停 / 暂停")
        if v == "home":
            out.plan = Plan(intent.raw, (PlanStep("go_home", {}),))
            return out
        if v == "goto":
            kind, value, clar = self._target(intent.target, objects, robot)
            if clar:
                out.clarification = clar
                return out
            place = value if kind == "place" else self.surface_place.get(str(value), "")
            if kind == "container":
                c = next(o for o in objects if o["id"] == value)
                place = self.surface_place.get(str(c.get("surface")), "")
            if not place:
                raise PlanningError(f"去不了“{intent.target}”")
            out.plan = Plan(intent.raw, (PlanStep("navigate_to", {"target": place}),))
            return out
        if v == "put_back":
            if holding is None:
                raise PlanningError("手里没有东西")
            out.plan = Plan(intent.raw, (PlanStep("put_back", {"object_id": holding}),))
            return out
        if v == "tidy":
            return self._compile_tidy(intent, objects, robot)
        if v in ("open", "close", "press"):
            return self._compile_part(intent)

        # move / fetch / find：先落地物体
        exclude: set[str] = set()
        ref, g = self._ground_object(intent.object, objects, robot, exclude)
        if v == "find":
            if g.status == "ok":
                o = next(x for x in objects if x["id"] == g.object_id)
                place = self.surface_place.get(str(o.get("surface") or ""), "")
                out.notes.append(
                    f"{o.get('description', g.object_id)}在{o.get('surface') or '未知位置'}"
                )
                out.plan = Plan(
                    intent.raw,
                    (PlanStep("navigate_to", {"target": place}),)
                    if place
                    else (PlanStep("look_at", {"surface": str(o.get("surface"))}),),
                )
                out.bindings[intent.object] = str(g.object_id)
                return out
            if g.status == "ambiguous":
                out.clarification = Clarification(
                    g.question, options_from_candidates(g.candidates), "object"
                )
                return out
            search = self._search_steps(ref)
            if not search or searched:
                raise PlanningError(f"找不到“{intent.object}”")
            out.plan = Plan(intent.raw, tuple(search))
            out.notes.append("先去常放的地方找找")
            return out

        if g.status == "ambiguous" and intent.count == 1:
            out.clarification = Clarification(
                g.question, options_from_candidates(g.candidates), "object"
            )
            return out
        if g.status == "ambiguous" and g.candidates:
            g.object_id = str(g.candidates[0]["id"])  # "所有 / 两个"：歧义本身就是要全部
        if g.status == "not_found":
            search = self._search_steps(ref)
            if searched or not search:
                out.clarification = Clarification(
                    f"没有看到“{intent.object}”。它在哪个台面上？",
                    self._surface_options(),
                    "object",
                )
                return out
            # 先搜索，执行时由上层重新编译（搜索后世界模型更新）
            out.plan = Plan(intent.raw, tuple(search))
            out.notes.append("没看到它，先去常放的地方找找")
            out.bindings["__replan__"] = "1"
            return out

        # 目标
        if v == "fetch":
            kind, value = (
                "place",
                self.vocab.places.get(intent.target, "") or self.default_fetch_place,
            )
            if intent.target:
                kind, value2, clar = self._target(intent.target, objects, robot)
                if clar:
                    out.clarification = clar
                    return out
                value = str(value2)
        else:
            if not intent.target:
                out.clarification = Clarification("要放到哪里？", self._surface_options(), "target")
                return out
            kind, value2, clar = self._target(intent.target, objects, robot)
            if clar:
                out.clarification = clar
                return out
            value = str(value2)

        # 数量：-1 = 所有符合的，n = 前 n 个
        ids = [str(g.object_id)]
        if intent.count != 1:
            same = [c for c in g.candidates if c["score"] >= 0.85 * g.candidates[0]["score"]]
            ids = [str(c["id"]) for c in same]
            if intent.count > 0:
                if len(ids) < intent.count:
                    out.notes.append(f"只看到 {len(ids)} 个")
                ids = ids[: intent.count]
        if kind == "container":
            ids = [i for i in ids if i != value]
        steps: list[PlanStep] = []
        by_id = {str(o["id"]): o for o in objects}
        for oid in ids:
            steps += self._pick_steps(oid, by_id[oid])
            steps += self._place_steps(kind, value, objects)
            out.bindings[oid] = value
        out.plan = Plan(intent.raw, tuple(_dedupe_nav(steps)))
        return out

    def _compile_tidy(
        self,
        intent: Intent,
        objects: Sequence[Mapping[str, Any]],
        robot: tuple[float, float, float] | None,
    ) -> Compiled:
        out = Compiled()
        ref = self.reference(intent.target or intent.object)
        sid = ref.surface
        if sid is None:
            out.clarification = Clarification("收拾哪里？", self._surface_options(), "target")
            return out
        on = [
            o
            for o in objects
            if o.get("surface") == sid
            and not o.get("held_by")
            and o.get("category") not in self.vocab.containers
        ]
        if not on:
            out.plan = Plan(intent.raw, (PlanStep("look_at", {"surface": sid}),))
            out.notes.append("台面上没有需要收拾的东西（先去看一眼确认）")
            return out
        steps: list[PlanStep] = []
        for o in on:
            dest = self.vocab.home_of.get(str(o.get("category")), self.vocab.home_of.get("*", ""))
            if not dest or dest == sid:
                continue
            steps += self._pick_steps(str(o["id"]), o)
            if dest.startswith("container:"):
                cat = dest.split(":", 1)[1]
                c = next((x for x in objects if x.get("category") == cat), None)
                steps += (
                    self._place_steps("container", str(c["id"]), objects)
                    if c
                    else self._place_steps("surface", self.vocab.home_of.get("*", sid), objects)
                )
            else:
                steps += self._place_steps("surface", dest, objects)
            out.bindings[str(o["id"])] = dest
        if not steps:
            out.notes.append("台面上的东西都在该在的地方")
            steps = [PlanStep("look_at", {"surface": sid})]
        out.plan = Plan(intent.raw, tuple(_dedupe_nav(steps)))
        return out


def _dedupe_nav(steps: Sequence[PlanStep]) -> list[PlanStep]:
    """连续两次去同一个地点只保留一次。"""
    out: list[PlanStep] = []
    for s in steps:
        if (
            out
            and s.skill == "navigate_to"
            and out[-1].skill == "navigate_to"
            and out[-1].args.get("target") == s.args.get("target")
        ):
            continue
        out.append(s)
    return out
