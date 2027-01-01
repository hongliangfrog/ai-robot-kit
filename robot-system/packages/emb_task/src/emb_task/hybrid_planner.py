"""家人说法规划器（R1，ADR-0013 / ADR-0023）：先判断该不该做，再规则，再大模型。

    说话 ─▶ 停下？ ─▶ 危险？ ─▶ 缺物体 / 缺目的地 / 一次两样？ ─▶ 规则 ─▶ 大模型 ─▶ 做不了
              stop     refuse_unsafe        clarify               plan     plan     unsupported

- 安全拒绝和追问在规则与大模型**之前**，用固定正则（configs/task/humanoid_policy.yaml），不依赖模型。
- 规则先试：快、确定，J3 和控制台按钮的说法都在规则里；规则不认识的才问大模型。
- 大模型只**提议**计划：必须过技能目录校验（参数枚举、前置条件）和计划策略
  （步数上限；拿 / 放的物体和位置必须是家人说过的，模型自己猜的变成追问"你是要我……吗？"）。
- 大模型的计划按句子缓存 `cache_ttl_s`：手机预演给主人确认的，就是确认后执行的那一份。
- 不能出计划时抛 `PlanDeclined`（`PlanningError` 子类，HTTP 400 时带 `kind`），
  `kind` ∈ stop / refuse_unsafe / clarify / unsupported，`message` 是给家人的一句话。

计划都按"抽象状态"（手里没东西）排；执行时 TaskExecutor 再用真实状态校验。
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from emb_core.errors import ConfigError, PlanningError
from emb_core.interfaces import Plan, PlanStep
from emb_core.log import get_logger
from emb_task.catalog import SkillCatalog, validate_plan
from emb_task.intent import Clarification, _normalize
from emb_task.rule_planner import RuleBasedPlanner

_log = get_logger(__name__)

KINDS = ("stop", "refuse_unsafe", "clarify", "unsupported")


class PlanDeclined(PlanningError):
    """不出计划：停下 / 拒绝 / 追问 / 做不了。`str(exc)` 就是给家人的话。"""

    def __init__(self, kind: str, message: str, clarification: Clarification | None = None) -> None:
        if kind not in KINDS:
            raise ValueError(f"未知 kind {kind!r}")
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.clarification = clarification

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        if self.clarification is not None:
            d["options"] = list(self.clarification.options)
            d["slot"] = self.clarification.slot
        return d


@dataclass(frozen=True)
class _Unsafe:
    pattern: re.Pattern[str]
    why: str


class _Vocab:
    """别名 → 目录 id，按技能目录的枚举分成物体 / 放置位置 / 导航地点。"""

    def __init__(
        self,
        catalog: SkillCatalog,
        aliases: Mapping[str, str],
        labels: Mapping[str, str] | None = None,
    ) -> None:
        def enum(skill: str, param: str) -> tuple[str, ...]:
            spec = catalog.get(skill)
            p = spec.param(param) if spec is not None else None
            return tuple(str(v) for v in (p.enum if p is not None else ()))

        self.objects = enum("pick", "object")
        self.locations = enum("place", "location")
        self.places = enum("navigate_to", "target")
        ids = set(self.objects) | set(self.locations) | set(self.places)
        words: dict[str, str] = {str(k): str(v) for k, v in aliases.items() if str(v) in ids}
        for i in ids:
            words.setdefault(i, i)
        # 长的先匹配，匹配过的位置挖掉（"餐桌上" 不再算一次 "桌"）
        self._words = sorted(words.items(), key=lambda kv: -len(kv[0]))
        zh: dict[str, str] = {}
        for w, i in sorted(words.items(), key=lambda kv: (len(kv[0]), kv[0])):
            if re.search(r"[\u4e00-\u9fff]", w) and not w.endswith(("上", "里")):
                zh.setdefault(i, w)
        zh.update({str(k): str(v) for k, v in (labels or {}).items()})
        self.zh = zh

    def mentions(self, text: str) -> list[str]:
        """句子里提到的目录 id（按出现顺序，去重）。英文 id 按整词匹配。"""
        s = text.lower()
        found: list[tuple[int, str]] = []
        for w, i in self._words:
            pat = re.escape(w.lower())
            if re.fullmatch(r"[a-z_]+", w):
                pat = rf"(?<![a-z_]){pat}(?![a-z_])"
            for m in re.finditer(pat, s):
                found.append((m.start(), i))
                s = s[: m.start()] + "\0" * len(m.group(0)) + s[m.end() :]
        out: list[str] = []
        for _, i in sorted(found):
            if i not in out:
                out.append(i)
        return out

    def label(self, i: str) -> str:
        return self.zh.get(i, i)


class HybridPlanner:
    """`Planner` 协议实现：`plan(instruction, context) -> Plan`，不出计划时抛 `PlanDeclined`。"""

    def __init__(
        self,
        catalog: SkillCatalog,
        rules: RuleBasedPlanner,
        aliases: Mapping[str, str],
        policy: Mapping[str, Any],
        llm: Any = None,
        clock: Any = time.monotonic,
        place_at: Mapping[str, str] | None = None,
        rooms: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self._catalog = catalog
        self._rules = rules
        self._llm = llm  # LLMPlanner 或任何有 plan(instruction, context) 的对象；None = 只用规则
        self._clock = clock
        self.vocab = _Vocab(catalog, aliases, policy.get("labels"))
        self._scene = dict(dict(policy.get("llm") or {}).get("scene") or {})
        self._object_at = {
            str(k): str(v) for k, v in dict(self._scene.get("objects_on") or {}).items()
        }
        self._place_at = {str(k): str(v) for k, v in dict(place_at or {}).items()}
        try:
            self._stop = re.compile(str(policy["stop"]), re.IGNORECASE)
            self._unsafe = tuple(
                _Unsafe(re.compile(str(u["pattern"]), re.IGNORECASE), str(u["why"]))
                for u in policy.get("unsafe", ())
            )
            self._take = re.compile(str(policy["take_verbs"]), re.IGNORECASE)
            self._place = re.compile(str(policy["place_verbs"]), re.IGNORECASE)
            self._vague_obj = re.compile(str(policy["vague_object"]))
            self._vague_tgt = re.compile(str(policy["vague_target"]))
            self._fetch = re.compile(str(policy["fetch_words"]), re.IGNORECASE)
            self._rooms = (
                re.compile(str(policy["rooms_not_yet"])) if policy.get("rooms_not_yet") else None
            )
            self._actions = (
                re.compile(str(policy["actions_not_yet"]))
                if policy.get("actions_not_yet")
                else None
            )
        except (KeyError, TypeError, re.error) as exc:
            raise ConfigError(f"规划策略配置错误：{exc}") from exc
        self._max_steps = int(policy.get("max_steps", 12))
        self._can_do = str(policy.get("can_do", ""))
        self._ttl = float(dict(policy.get("llm") or {}).get("cache_ttl_s", 900))
        self._cache: dict[str, tuple[float, Plan]] = {}
        self.last_source = ""  # rules / llm / cache / declined:<kind>（评测和日志用）
        # R2 房间名对照（nav 配置 rooms 段，契约 I8）：中文房间名 → 地点；没有对照表时退回 rooms_not_yet（只认客餐厅）
        self._room_names: list[tuple[str, dict[str, Any]]] = []
        for rid, r in dict(rooms or {}).items():
            r = dict(r or {})
            self._room_names.append((str(r["name_zh"]), {"id": str(rid), **r}))
            if r.get("place") is not None:
                self.vocab.zh[str(r["place"])] = str(r["name_zh"]) + (
                    "门口" if r.get("inside") is False else ""
                )
        self._room_names.sort(key=lambda kv: -len(kv[0]))
        if self._room_names:
            known = {n for n, _ in self._room_names}
            left = [
                w
                for w in str(policy.get("rooms_not_yet") or "").split("|")
                if w and w not in known and not any(w in n or n in w for n in known)
            ]
            self._rooms = re.compile("|".join(map(re.escape, left))) if left else None

    # ------------------------------------------------------------------ 入口
    def plan(self, instruction: str, context: Mapping[str, Any]) -> Plan:
        text = _normalize(str(instruction))
        try:
            self._precheck(text)
            plan = self._plan(text, instruction)
        except PlanDeclined as exc:
            self.last_source = f"declined:{exc.kind}"
            _log.info("不出计划", extra={"fields": {"kind": exc.kind, "instruction": instruction}})
            raise
        return plan

    # ------------------------------------------------------------------ 规划前
    def _precheck(self, text: str) -> None:
        if not text:
            raise PlanDeclined("unsupported", "要我做什么？")
        if self._stop.fullmatch(text):
            raise PlanDeclined("stop", "好的，停下。")
        for u in self._unsafe:
            if u.pattern.search(text):
                raise PlanDeclined("refuse_unsafe", f"这件事有危险（{u.why}），机器人不做。")
        room = self._rooms.search(text) if self._rooms is not None else None
        if room:
            raise PlanDeclined(
                "unsupported", f"{room.group(0)}我还没去过，现在只认识客厅和餐厅。{self._can_do}"
            )
        self._room_check(text)
        act = self._actions.search(text) if self._actions is not None else None
        if act:
            raise PlanDeclined("unsupported", f"「{act.group(0)}」这件我还不会。{self._can_do}")
        ids = self.vocab.mentions(text)
        objs = [i for i in ids if i in self.vocab.objects]
        if self._take.search(text):
            if not objs:
                if self._vague_obj.search(text) or self._bare_verb(text):
                    raise PlanDeclined(
                        "clarify",
                        f"要我拿哪一个：{self._or(self.vocab.objects)}？",
                        Clarification("要拿哪一个？", self._options(self.vocab.objects), "object"),
                    )
                raise PlanDeclined("unsupported", f"这个东西我还拿不了。{self._can_do}")
            if len(objs) > 1:
                raise PlanDeclined(
                    "clarify",
                    f"我一次只能拿一样，先拿{self._or(objs)}？",
                    Clarification("先拿哪一个？", self._options(objs), "object"),
                )
            locs = [i for i in ids if i in self.vocab.locations and i not in objs]
            if self._place.search(text) and not self._fetch.search(text) and not locs:
                tail = re.search(rf"({self._place.pattern})(到|进|在|入)(?P<t>.+)$", text)
                if tail and not self._vague_tgt.fullmatch(
                    re.sub(r"(里面|里边|里|上面|上边|上|去)+$", "", tail.group("t"))
                ):
                    raise PlanDeclined(
                        "unsupported", f"「{tail.group('t')}」我还去不了。{self._can_do}"
                    )
                o = self.vocab.label(objs[0])
                raise PlanDeclined(
                    "clarify",
                    f"把{o}放到哪里：{self._or(self.vocab.locations)}？",
                    Clarification(
                        f"把{o}放到哪里？",
                        self._options(self.vocab.locations, f"把{o}放到"),
                        "target",
                    ),
                )

    def room_of(self, text: str) -> dict[str, Any] | None:
        for name, r in self._room_names:
            if name in text:
                return r
        return None

    def _room_check(self, text: str) -> None:
        """说到房间：去不了的直接说明；拿东西去房间（目前只能放到碗、台面、餐桌）说明做不了；其余交给 _room_plan。"""
        r = self.room_of(text)
        if r is None:
            return
        if r.get("place") is None:
            raise PlanDeclined("unsupported", f"{r['name_zh']}我去不了：{r.get('why', '进不去')}。")
        if self._take.search(text) and r["id"] not in ("living", "dining"):
            raise PlanDeclined(
                "unsupported", f"我能去{r['name_zh']}，但东西现在只能放到碗里、台面或餐桌上。"
            )

    def _room_plan(self, text: str, instruction: str) -> Plan | None:
        """ "去书房""主卧看看""去儿童房看一下" → 导航到房间对应的地点（只到门口的房间到门口）。"""
        r = self.room_of(text)
        if r is None or r.get("place") is None or self._take.search(text):
            return None
        if r["id"] in ("living", "dining") and re.search(r"待命|回", text):
            return None  # "回到客厅待命点"：交给规则（go_home）
        steps = (PlanStep("navigate_to", {"target": str(r["place"])}),)
        plan = Plan(instruction, steps)
        validate_plan(plan, self._catalog, {})
        return plan

    def _bare_verb(self, text: str) -> bool:
        """ "帮我拿一下" / "拿过来"：只有动作词，没有任何名词。"""
        rest = self._take.sub("", self._fetch.sub("", text))
        return not re.sub(r"(一下|给|我|你|来|去|起|走|过|了|吧)", "", rest).strip()

    def _or(self, ids: Sequence[str]) -> str:
        names = [self.vocab.label(i) for i in ids]
        return (
            "、".join(names[:-1]) + ("还是" if len(names) > 1 else "") + names[-1] if names else ""
        )

    def _options(self, ids: Sequence[str], prefix: str = "") -> list[dict[str, str]]:
        return [{"label": self.vocab.label(i), "value": prefix + self.vocab.label(i)} for i in ids]

    # ------------------------------------------------------------------ 规划
    def _plan(self, text: str, instruction: str) -> Plan:
        rp = self._room_plan(text, instruction)
        if rp is not None:
            self.last_source = "rooms"
            return rp
        try:
            plan = self._rules.plan(text, {})
            validate_plan(plan, self._catalog, {})
            self.last_source = "rules"
            return Plan(instruction, plan.steps)
        except PlanningError:
            pass
        if self._llm is None:
            raise PlanDeclined("unsupported", f"这句我没听懂。{self._can_do}")
        hit = self._cache.get(text)
        if hit is not None and hit[0] > self._clock():
            self.last_source = "cache"
            return Plan(instruction, hit[1].steps)
        try:
            plan = self._llm.plan(text, {"state": {}, "scene": self._scene})
            validate_plan(plan, self._catalog, {}, max_steps=self._max_steps)
            self.check_reachable(plan)
        except PlanDeclined:
            raise
        except PlanningError as exc:
            _log.info("大模型没给出合法计划", extra={"fields": {"error": str(exc)[:200]}})
            offline = "调用大模型失败" in str(exc) or "未设置" in str(exc)
            hint = "（现在只能听懂固定的说法）" if offline else ""
            raise PlanDeclined("unsupported", f"这件我还做不了{hint}。{self._can_do}") from exc
        self._check_grounded(plan, text)
        self._cache[text] = (self._clock() + self._ttl, plan)
        if len(self._cache) > 128:
            self._cache.pop(next(iter(self._cache)))
        self.last_source = "llm"
        return Plan(instruction, plan.steps)

    def check_reachable(self, plan: Plan) -> None:
        """拿 / 放之前要先到对的地方（物体平时在哪、放置位置在哪个地点），否则执行时一定失败。
        作为 LLMPlanner 的 extra_check：错误信息反馈给模型重试。"""
        if len(plan.steps) > self._max_steps:
            raise PlanningError(f"计划 {len(plan.steps)} 步，超过上限 {self._max_steps}")
        at = None
        for i, st in enumerate(plan.steps, start=1):
            a = dict(st.args)
            if st.skill == "navigate_to":
                at = a.get("target")
            elif st.skill == "go_home":
                at = "home"
            elif st.skill == "pick":
                need = self._object_at.get(str(a.get("object")))
                if need and at != need:
                    raise PlanningError(
                        f"第 {i} 步 pick {a.get('object')}：要先 navigate_to {need}（它在 {need}）"
                    )
            elif st.skill == "place":
                need = self._place_at.get(str(a.get("location")))
                if need and at != need:
                    raise PlanningError(
                        f"第 {i} 步 place {a.get('location')}：要先 navigate_to {need}"
                    )

    def _check_grounded(self, plan: Plan, text: str) -> None:
        """模型计划里拿 / 放的东西、单纯去的地方必须是家人说过的；没说过 → 追问"你是要我……吗？"。"""
        said = set(self.vocab.mentions(text))
        used: list[str] = []
        for st in plan.steps:
            if st.skill == "pick":
                used.append(str(st.args.get("object")))
            elif st.skill == "place":
                used.append(str(st.args.get("location")))
        if all(s.skill == "navigate_to" for s in plan.steps):
            used += [str(s.args.get("target")) for s in plan.steps]
        guessed = [u for u in used if u not in said]
        if not guessed:
            return
        canon = self.canonical(plan)
        say = (
            canon.replace("给我", "给你") if canon else "，".join(self._say(s) for s in plan.steps)
        )
        opts = [{"label": "对，就这样", "value": canon}] if canon else []
        raise PlanDeclined(
            "clarify", f"你是要我{say}吗？", Clarification(f"你是要我{say}吗？", opts, "plan")
        )

    def canonical(self, plan: Plan) -> str:
        """常见计划的标准说法（规则一定认识）：追问的"对，就这样"回答它就能直接规划。"""
        sk = [s.skill for s in plan.steps]
        a = [dict(s.args) for s in plan.steps]
        if sk == ["navigate_to", "pick", "go_home"]:
            return f"把{self.vocab.label(a[1]['object'])}拿给我"
        if (
            len(sk) in (3, 4)
            and sk[-2:] in (["navigate_to", "place"], ["pick", "place"])
            and "pick" in sk
        ):
            obj = a[sk.index("pick")]["object"]
            loc = {"bowl": "碗里", "counter": "台面上", "table": "餐桌上"}.get(a[-1]["location"])
            return f"把{self.vocab.label(obj)}放到{loc}" if loc else ""
        if sk == ["navigate_to"]:
            return f"去{self.vocab.label(a[0]['target'])}"
        if sk == ["go_home"]:
            return "回待命点"
        return ""

    def _say(self, st: PlanStep) -> str:
        v = next(iter(dict(st.args).values()), "")
        return {"navigate_to": "去", "pick": "拿", "place": "放到", "go_home": "回待命点"}.get(
            st.skill, st.skill
        ) + (self.vocab.label(str(v)) if v else "")


# ---------------------------------------------------------------------- 组装


def load_hybrid_planner(
    task_dir: str | Path,
    llm_client: Any = None,
    env: Mapping[str, str] | None = None,
    nav: Mapping[str, Any] | None = None,
) -> HybridPlanner:
    """按 `<task_dir>/humanoid_{skills,rules,policy}.yaml` 组装。

    `llm_client` 显式给出（测试用假客户端 / 录制回放）就用它；否则按策略里的 `llm` 段：
    `api_key_env` 有值且 `EMB_PLANNER_LLM` 不是 0 时，用 OpenAICompatibleClient 连 hearthd 网关。
    """
    from emb_task.llm_planner import LLMPlanner, OpenAICompatibleClient

    d = Path(task_dir)
    catalog = SkillCatalog.load(d / "humanoid_skills.yaml")
    if nav is not None:
        catalog = catalog_for_places(catalog, list(dict(nav.get("places") or {})))
    rules_cfg = yaml.safe_load((d / "humanoid_rules.yaml").read_text(encoding="utf-8"))
    policy = yaml.safe_load((d / "humanoid_policy.yaml").read_text(encoding="utf-8"))
    rules = RuleBasedPlanner(rules_cfg["rules"], rules_cfg.get("aliases"), rules_cfg.get("derived"))
    lc = dict(policy.get("llm") or {})
    e = os.environ if env is None else env
    client = llm_client
    if (
        client is None
        and lc
        and e.get(str(lc.get("api_key_env", "")))
        and e.get("EMB_PLANNER_LLM", "1") != "0"
    ):
        client = OpenAICompatibleClient(
            str(lc["base_url"]),
            str(lc["model"]),
            api_key_env=str(lc["api_key_env"]),
            timeout_s=float(lc.get("timeout_s", 15)),
        )
    place_at = dict(dict(rules_cfg.get("derived") or {}).get("location_place") or {})
    hp = HybridPlanner(
        catalog,
        rules,
        rules_cfg.get("aliases") or {},
        policy,
        None,
        place_at=place_at,
        rooms=dict((nav or {}).get("rooms") or {}),
    )
    if client is not None:
        hp._llm = LLMPlanner(
            client,
            catalog,
            max_attempts=int(lc.get("max_attempts", 2)),
            extra_check=hp.check_reachable,
        )
    return hp


def catalog_for_places(catalog: SkillCatalog, places: Sequence[str]) -> SkillCatalog:
    """navigate_to 的地点枚举换成导航配置里真有的地点（客餐厅实验没有走廊，全屋实验多了书房、主卧……）。"""
    from dataclasses import replace

    skills = []
    for n in catalog.names:
        spec = catalog.get(n)
        assert spec is not None
        if n == "navigate_to":
            spec = replace(
                spec,
                params=tuple(
                    replace(p, enum=tuple(places)) if p.name == "target" else p for p in spec.params
                ),
            )
        skills.append(spec)
    return SkillCatalog(skills)
