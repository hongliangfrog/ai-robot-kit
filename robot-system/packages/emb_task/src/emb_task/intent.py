"""自然语言 → 结构化意图（ADR-0023）：让机器人听懂"说法不固定"的指令。

分层（产业界的"理解 / 落地 / 执行"分离，参考 SayCan、Code-as-Policies、Gemini Robotics-ER + VLA 的分工）：

    说话 ──▶ 意图解析（本模块）──▶ 意图 Intent（动词 + 物体指代 + 目标指代 + 数量）
                │  ① 规则解析器 RuleIntentParser：确定性、离线、覆盖常见中文句式与口语变体
                │  ② 可选 LLMIntentParser：任意说法；输出同样的 JSON 意图，经 schema 校验，失败回退规则
             ──▶ 指代落地（grounding.ground，在场景图上找实例；歧义 → 追问）
             ──▶ 计划编译（compile_plan：意图 + 落地结果 → 技能序列，经技能目录校验）

意图是小而封闭的 schema：大模型只负责"理解"，不直接产生动作，输出不合法时回退规则解析，安全性不依赖模型。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from emb_core.errors import PlanningError

VERBS = (
    "move",
    "fetch",
    "goto",
    "home",
    "tidy",
    "find",
    "put_back",
    "stop",
    "open",
    "close",
    "press",
)


@dataclass(frozen=True)
class Intent:
    """结构化意图。

    - move：把 object 放到 target（物体 → 支撑面 / 容器）
    - fetch：把 object 拿过来（给用户：拿到 home 或 target 地点）
    - goto：去 place
    - home：回待命点
    - tidy：把 surface 上的东西收到 target（默认按"归位表"）
    - find：找 object（导航过去看，报告在哪里）
    - put_back：把手里的东西放回原处
    - open / close：打开 / 关上 object（抽屉、柜门，场景图 `articulated`）
    - press：按 object（按钮、开关，场景图 `buttons`）
    """

    verb: str
    object: str = ""  # 物体指代短语（"红色方块"、"那个小的"、"obj_3"）
    target: str = ""  # 目标指代短语（"碗里"、"柜台"、"沙发"）
    count: int = 1  # "两个杯子" / "所有杯子" → -1
    raw: str = ""
    source: str = "rules"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verb": self.verb,
            "object": self.object,
            "target": self.target,
            "count": self.count,
        }


@dataclass
class Clarification:
    """需要用户回答的问题（歧义、缺信息）。`options` 给控制台做按钮。"""

    question: str
    options: list[dict[str, str]] = field(
        default_factory=list
    )  # [{"label": 显示文字, "value": 回答内容}]
    slot: str = ""  # object / target


# ---------------------------------------------------------------- 规则解析

_CN_NUM = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5}
_POLITE = r"^(请你|请|麻烦你|麻烦|帮我|帮忙|能不能|可不可以|可以|劳驾|快点|快)+"
_TAIL = r"(吧|吗|呢|啊|呀|好吗|好不好|谢谢|，|。|！|!|\?|？|\s)+$"

# (正则, verb, object 组, target 组)。按顺序匹配；越具体越靠前。
_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"^(停|停下|停止|别动|stop)$", "stop"),
    (r"^(回家|回去|待命|回到待命点|回原位|go home|return)$", "home"),
    (r"^(把|将)?(?P<obj>.+?)(打开|拉开|开一下|open)$", "open"),
    (r"^(打开|拉开|开)(一下)?(?P<obj>.+?)$", "open"),
    (r"^(把|将)?(?P<obj>.+?)(关上|关好|推上|合上|关一下|close)$", "close"),
    (
        r"^(关上|关好|推上|合上|关)(一下)?(?P<obj>.+?)$",
        "close",
    ),  # 单字 "关" 在最后，且后接可选"一下"
    # 长的前缀放前面：正则分支按顺序尝试，"按" 在前时 "按一下开关" 会被拆成 按 + "一下开关"
    (r"^(按一下|按下|摁一下|点一下|按|摁)(?P<obj>.+?)$", "press"),
    (r"^(把|将)?(?P<obj>.+?)(按一下|按下)$", "press"),
    (r"^(把|将)?(?P<obj>.+?)(放回|放回去|还原|归位)(原处|原位|原来的地方)?$", "put_back"),
    (
        r"^(把|将)(?P<obj>.+?)(都|全部|全)?(放到|放进|放在|放入|搬到|挪到|移到|拿到|送到|扔到|扔进|丢到|丢进|装进)(?P<tgt>.+?)(里面|里边|里|上面|上边|上|那里|那边|去)?$",
        "move",
    ),
    (
        r"^(拿|取|抓|捡)(起|走)?(?P<obj>.+?)(放到|放进|放在|放)(?P<tgt>.+?)(里面|里边|里|上面|上边|上|那里|那边|去)?$",
        "move",
    ),
    (
        r"^(?P<obj>.+?)(放到|放进|放在|挪到|搬到)(?P<tgt>.+?)(里面|里边|里|上面|上边|上|那里|那边|去)?$",
        "move",
    ),
    (r"^(收拾|整理|清理|收一下|收|清)(一下)?(?P<tgt>.+?)(上的东西|上面的东西|上面|上)?$", "tidy"),
    (r"^(把|将)?(?P<obj>.+?)(拿|取|递|带|送)(给我|过来|来|给你|到我这|到我这里)$", "fetch"),
    (r"^(拿|取|递|带)(一下)?(?P<obj>.+?)(给我|过来|来)?$", "fetch"),
    (r"^(找一下|找找|找|看一下|看看)(?P<obj>.+?)(在哪|在哪里|在哪儿)?$", "find"),
    (r"^(?P<obj>.+?)(在哪|在哪里|在哪儿)$", "find"),
    (r"^(去|到|前往|过去|走到|移动到|go to )(?P<tgt>.+?)(那边|那里|旁边|看看|一下)?$", "goto"),
    (r"^(?P<tgt>.+?)(那边|那里)$", "goto"),
)


def _normalize(text: str) -> str:
    t = text.strip()
    t = re.sub(_TAIL, "", t)
    for _ in range(3):
        t2 = re.sub(_POLITE, "", t)
        # "你去 X"、"你把 X ……"：句首的"你"是称呼，不是物体
        t2 = re.sub(r"^你(?=[去到把将拿找看回收打开关按])", "", t2)
        if t2 == t:
            break
        t = t2
    t = re.sub(_TAIL, "", t)
    return t.strip()


def _count(obj: str) -> tuple[str, int]:
    m = re.match(r"^(所有的?|全部的?|每个|all )(.+)$", obj)
    if m:
        return m.group(2), -1
    m = re.match(r"^(\d+|[一两二三四五])(个|只|件|块)(.+)$", obj)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else _CN_NUM[m.group(1)]
        return m.group(3), n
    return re.sub(r"^(一个|一只|一块|个|那个|这个)", "", obj) or obj, 1


class RuleIntentParser:
    """确定性规则解析器：常见中文句式与口语变体（礼貌词、语气词、量词、"都/全部"）。"""

    def parse(self, text: str) -> Intent:
        t = _normalize(text)
        if not t:
            raise PlanningError("指令为空")
        for pat, verb in _PATTERNS:
            m = re.match(pat, t, flags=re.IGNORECASE)
            if not m:
                continue
            g = m.groupdict()
            obj, n = _count((g.get("obj") or "").strip())
            if g.get("obj") and re.search(r"(都|全部|全)(放|搬|挪|拿|送|扔|丢|装)", t):
                n = -1
            tgt = (
                re.sub(
                    r"(里面|里边|里|上面|上边|上|那里|那边|去)+$", "", (g.get("tgt") or "").strip()
                )
                or (g.get("tgt") or "").strip()
            )
            return Intent(verb, obj if g.get("obj") else "", tgt, n, text)
        raise PlanningError(f"没听懂：{text}")


# ---------------------------------------------------------------- 大模型解析（可选）

INTENT_PROMPT = """你是家庭服务机器人的指令理解模块。把用户的话解析成 JSON 意图，只输出 JSON。
verb 只能是：move（把物体放到某处）、fetch（把物体拿给用户）、goto（去某地）、home（回待命点）、
tidy（收拾某个台面）、find（找东西）、put_back（放回原处）、stop（停下）、
open / close（打开 / 关上抽屉或柜门）、press（按按钮或开关）。
object / target 用用户原话里的指代短语（保留颜色、大小、位置等修饰），不要编造场景里没有的东西。
count：1 表示一个，-1 表示全部。
当前场景（机器人看到的物体与台面）：
{scene}

格式：{{"verb": "...", "object": "...", "target": "...", "count": 1}}
听不懂时输出 {{"verb": "unknown", "reason": "..."}}。"""


class LLMIntentParser:
    """大模型意图解析：任意说法 → 同一个意图 schema；输出不合法或模型不可用 → 回退规则解析。"""

    def __init__(self, client: Any, fallback: RuleIntentParser | None = None) -> None:
        self.client = client
        self.fallback = fallback or RuleIntentParser()
        self.last_error = ""

    def parse(self, text: str, scene: Mapping[str, Any] | None = None) -> Intent:
        try:
            return self.fallback.parse(text)
        except PlanningError:
            pass  # 规则听不懂的才问模型（快、确定、省钱）
        msgs = [
            {
                "role": "system",
                "content": INTENT_PROMPT.format(scene=json.dumps(scene or {}, ensure_ascii=False)),
            },
            {"role": "user", "content": text},
        ]
        try:
            reply = str(self.client.complete(msgs)).strip()
            m = re.search(r"\{.*\}", reply, flags=re.DOTALL)
            d = json.loads(m.group(0) if m else reply)
            verb = str(d.get("verb", ""))
            if verb not in VERBS:
                raise PlanningError(f"没听懂：{d.get('reason', text)}")
            count = int(d.get("count", 1))
            return Intent(
                verb,
                str(d.get("object", "") or ""),
                str(d.get("target", "") or ""),
                -1 if count < 0 else max(1, count),
                text,
                "llm",
            )
        except PlanningError:
            raise
        except Exception as exc:  # 网络、JSON、字段类型错误：都当作听不懂，不执行
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise PlanningError(f"没听懂：{text}") from exc


def intent_from_dict(d: Mapping[str, Any], raw: str = "") -> Intent:
    verb = str(d.get("verb", ""))
    if verb not in VERBS:
        raise PlanningError(f"未知意图 {verb!r}")
    return Intent(
        verb, str(d.get("object", "")), str(d.get("target", "")), int(d.get("count", 1)), raw, "api"
    )


def options_from_candidates(cands: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    return [{"label": str(c.get("description") or c["id"]), "value": str(c["id"])} for c in cands]
