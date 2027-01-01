"""语言指代消解（ADR-0023）：把"那个红色的小东西""餐桌上的杯子""左边那个"解析到场景图里的具体实例。

分工（产业界的分层做法：语言模型负责理解，结构化模块负责落地和校验）：

- `parse_reference`：从中文短语里抽取**类别词、颜色、大小、支撑面、方位、序数**（确定性规则，覆盖常见说法）；
- `ground`：在场景图快照上打分排序，返回候选实例；多个候选分数接近 → **歧义**，交给上层追问，不猜；
- 大模型规划器输出的也是这种"指代描述"（或直接给实例 id），最终都走 `ground` 校验，保证不会操作不存在的东西。

本模块只依赖数据（场景图快照 = 字典列表），不依赖 emb_mapping，便于在任务层测试。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# 中文颜色词 → 规范名
COLOR_WORDS: dict[str, str] = {
    "红": "red",
    "橙": "orange",
    "橘": "orange",
    "黄": "yellow",
    "绿": "green",
    "青": "cyan",
    "蓝": "blue",
    "紫": "purple",
    "粉": "pink",
    "白": "white",
    "灰": "gray",
    "黑": "black",
    "棕": "brown",
    "咖啡色": "brown",
    "red": "red",
    "blue": "blue",
    "green": "green",
    "yellow": "yellow",
    "white": "white",
    "black": "black",
}
SIZE_WORDS: dict[str, str] = {
    "小": "small",
    "大": "large",
    "中": "medium",
    "small": "small",
    "big": "large",
    "large": "large",
}
SIDE_WORDS: dict[str, str] = {"左": "left", "右": "right", "left": "left", "right": "right"}
GENERIC_NOUNS = ("东西", "物体", "玩意", "那个", "这个", "它", "thing", "object", "one", "it")
DEICTIC = ("那个", "这个", "那", "这", "它")


@dataclass(frozen=True)
class Reference:
    """一个指代描述。空字段 = 不限制。"""

    text: str
    category: str | None = None  # 规范类别名（经别名表映射）
    color: str | None = None
    size: str | None = None
    surface: str | None = None  # 支撑面 id
    side: str | None = None  # 相对机器人：left / right
    object_id: str | None = None  # 直接指定实例（大模型规划器 / 控制台点选）

    @property
    def is_empty(self) -> bool:
        return not any(
            (self.category, self.color, self.size, self.surface, self.side, self.object_id)
        )


@dataclass
class Grounding:
    status: str  # "ok" / "ambiguous" / "not_found"
    object_id: str | None = None
    candidates: list[dict[str, Any]] = field(
        default_factory=list
    )  # 按分数降序，含 id / 描述 / score
    question: str = ""  # ambiguous / not_found 时给用户的追问


def parse_reference(
    text: str,
    category_aliases: Mapping[str, str],
    surface_aliases: Mapping[str, str],
) -> Reference:
    """中文 / 简单英文短语 → `Reference`。别名表：说法 → 规范名（长的先匹配）。"""
    t = text.strip()
    m = re.fullmatch(r"obj_\d+", t)
    if m:
        return Reference(t, object_id=t)
    low = t.lower()

    def first(table: Mapping[str, str]) -> tuple[str | None, str]:
        """最早出现、同位置最长的别名（"书桌上"里是"书桌"，不是"桌上"）。"""
        best: tuple[int, int, str] | None = None
        for k in table:
            i = low.find(k.lower())
            if i >= 0 and (best is None or (i, -len(k)) < (best[0], best[1])):
                best = (i, -len(k), k)
        return (table[best[2]], best[2]) if best else (None, "")

    surface, s_word = first(surface_aliases)
    rest = low.replace(s_word.lower(), " ") if s_word else low
    category = None
    for k in sorted(category_aliases, key=len, reverse=True):
        if k.lower() in rest:
            category = category_aliases[k]
            break
    color = next(
        (v for k, v in sorted(COLOR_WORDS.items(), key=lambda kv: -len(kv[0])) if k in rest), None
    )
    # "小杯子""小的""大号"：大小词后面紧跟 的 / 个 / 号 / 一点，或直接跟类别词
    nouns = (
        "|".join(re.escape(k) for k in sorted(category_aliases, key=len, reverse=True)) or "(?!)"
    )
    size = next(
        (v for k, v in SIZE_WORDS.items() if re.search(rf"{k}(的|个|号|一点|{nouns})", rest)), None
    )
    side = next(
        (v for k, v in SIDE_WORDS.items() if re.search(rf"{k}(边|侧|面|手边|\b)", rest)), None
    )
    return Reference(t, category, color, size, surface, side)


def _score(o: Mapping[str, Any], ref: Reference) -> float:
    """0 = 不符合；越大越符合。硬约束（类别、颜色、支撑面）不符直接 0。"""
    s = 1.0
    if ref.category:
        if o.get("category") == ref.category:
            s += 2.0
        elif o.get("category") in (None, "object"):
            # 不知道叫什么的东西：只有颜色 / 台面等其他描述也对得上时才可能是它（"黄色方块"→ 黄色未知物）
            if not (ref.color or ref.surface):
                return 0.0
            s += 0.3
        else:
            return 0.0
    if ref.color:
        if o.get("color") != ref.color:
            return 0.0
        s += 1.5
    if ref.surface:
        if o.get("surface") != ref.surface:
            return 0.0
        s += 1.0
    if ref.size:
        s += 1.0 if o.get("size") == ref.size else -0.5
    # 置信度只用来排除"很可能已经不在了"的旧记忆，不参与"用户指的是哪个"的判断：
    # 未注册物体的检测分数天然偏低，若按分数加权，歧义时会被已知物体压过去 → 不追问、拿错东西
    conf = float(o.get("confidence", 1.0) or 1.0)
    return s if conf >= 0.15 else s * conf


def ground(
    ref: Reference,
    objects: Sequence[Mapping[str, Any]],
    robot_xy_yaw: tuple[float, float, float] | None = None,
    ambiguity_ratio: float = 0.85,
) -> Grounding:
    """在场景图快照（`[{id, category, color, size, surface, position, confidence, description}]`）上消解指代。

    - `object_id` 直接给出时只校验存在；
    - 多个候选分数在最高分的 `ambiguity_ratio` 以内 → 若有方位词按左右排序选一个，否则返回 ambiguous；
    - 被拿在手里的物体不参与（`held_by` 非空）。
    """
    pool = [o for o in objects if not o.get("held_by")]
    if ref.object_id:
        hit = next((o for o in pool if o.get("id") == ref.object_id), None)
        if hit is None:
            return Grounding("not_found", question=f"没有找到 {ref.object_id}")
        return Grounding("ok", ref.object_id, [dict(hit, score=1.0)])
    if ref.is_empty:
        return Grounding(
            "ambiguous",
            candidates=[dict(o, score=0.0) for o in pool[:5]],
            question="你说的是哪一个？",
        )
    scored = sorted(((float(_score(o, ref)), o) for o in pool), key=lambda so: -so[0])
    scored = [(s, o) for s, o in scored if s > 0]
    if not scored:
        return Grounding("not_found", question=f"没有看到符合“{ref.text}”的东西")
    top = scored[0][0]
    close = [(s, o) for s, o in scored if s >= ambiguity_ratio * top]
    cands = [dict(o, score=round(s, 3)) for s, o in scored[:5]]
    if len(close) == 1:
        return Grounding("ok", str(close[0][1]["id"]), cands)
    if ref.side and robot_xy_yaw is not None:
        import math

        x, y, yaw = robot_xy_yaw

        def lateral(o: Mapping[str, Any]) -> float:
            px, py = float(o["position"][0]) - x, float(o["position"][1]) - y
            return -math.sin(yaw) * px + math.cos(yaw) * py  # 机体系 y（左正）

        pick = max(close, key=lambda so: lateral(so[1]) * (1 if ref.side == "left" else -1))
        return Grounding("ok", str(pick[1]["id"]), cands)
    desc = "、".join(str(o.get("description", o["id"])) for _, o in close[:4])
    return Grounding(
        "ambiguous", candidates=cands, question=f"有好几个符合的：{desc}。你说的是哪一个？"
    )
