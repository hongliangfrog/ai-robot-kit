"""符号任务规划（产业级清单 1.7）：STRIPS 式动作（前提 / 添加 / 删除）+ A* 搜索 + 启发式（忽略删除效果的 h_add）。

用在"多目标、顺序不明显"的任务上，例如"把杯子放进碗里，把碗放到柜台上"：规则 / 模板难以覆盖所有组合，
符号规划给出合法且步数最少的技能序列，再交给技能层执行。

    dom = Domain([Action("pick", ("?o", "?s"), pre={"handempty", "on ?o ?s", "at ?s"}, add={"holding ?o"},
                         delete={"handempty", "on ?o ?s"}), ...])
    plan = dom.plan(init={...}, goal={"in cup bowl"}, objects={"?o": [...], "?s": [...]})

- 动作带参数（`?x`），按对象类型实例化（接地）；
- 搜索：A*，g = 步数（或动作代价），h = h_add（松弛问题各目标原子的代价和），有上限 `max_expansions`；
- 输出 `[("pick", ("cup", "table")), ...]`；不可解 → None（上层追问或拒绝）。
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

Atom = str
State = frozenset[str]


@dataclass(frozen=True)
class Action:
    name: str
    params: tuple[str, ...]
    pre: frozenset[str] = frozenset()
    add: frozenset[str] = frozenset()
    delete: frozenset[str] = frozenset()
    cost: float = 1.0
    types: tuple[str, ...] = ()  # 每个参数的类型（与 objects 的键对应）；空 = 参数名本身即类型

    def __init__(
        self,
        name: str,
        params: Sequence[str],
        pre: Iterable[str] = (),
        add: Iterable[str] = (),
        delete: Iterable[str] = (),
        cost: float = 1.0,
        types: Sequence[str] = (),
    ) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "params", tuple(params))
        object.__setattr__(self, "pre", frozenset(pre))
        object.__setattr__(self, "add", frozenset(add))
        object.__setattr__(self, "delete", frozenset(delete))
        object.__setattr__(self, "cost", float(cost))
        object.__setattr__(self, "types", tuple(types) or tuple(params))


@dataclass(frozen=True)
class Ground:
    name: str
    args: tuple[str, ...]
    pre: frozenset[str]
    add: frozenset[str]
    delete: frozenset[str]
    cost: float


def _subst(atoms: frozenset[str], binding: Mapping[str, str]) -> frozenset[str]:
    out = set()
    for a in atoms:
        out.add(" ".join(binding.get(tok, tok) for tok in a.split()))
    return frozenset(out)


@dataclass
class Domain:
    actions: list[Action]
    grounded: list[Ground] = field(default_factory=list)

    def ground(self, objects: Mapping[str, Sequence[str]]) -> list[Ground]:
        out = []
        for a in self.actions:
            pools = [list(objects.get(t, [])) for t in a.types]
            for combo in itertools.product(*pools):
                if len(set(combo)) < len(combo):
                    continue  # 同一对象不能同时当两个参数
                b = dict(zip(a.params, combo))
                out.append(
                    Ground(
                        a.name,
                        tuple(combo),
                        _subst(a.pre, b),
                        _subst(a.add, b),
                        _subst(a.delete, b),
                        a.cost,
                    )
                )
        self.grounded = out
        return out

    @staticmethod
    def _h_add(state: State, goal: frozenset[str], acts: Sequence[Ground]) -> float:
        cost = {a: 0.0 for a in state}
        changed = True
        while changed:
            changed = False
            for g in acts:
                if all(p in cost for p in g.pre):
                    c = g.cost + sum(cost[p] for p in g.pre)
                    for a in g.add:
                        if c < cost.get(a, float("inf")):
                            cost[a] = c
                            changed = True
        return float(sum(cost.get(a, float("inf")) for a in goal))

    def plan(
        self,
        init: Iterable[str],
        goal: Iterable[str],
        objects: Mapping[str, Sequence[str]],
        max_expansions: int = 20000,
    ) -> list[tuple[str, tuple[str, ...]]] | None:
        acts = self.ground(objects)
        s0, G = frozenset(init), frozenset(goal)
        if s0 >= G:
            return []
        h0 = self._h_add(s0, G, acts)
        if h0 == float("inf"):
            return None
        tie = itertools.count()
        openq: list[tuple[float, int, float, State]] = [(h0, next(tie), 0.0, s0)]
        parent: dict[State, tuple[State, Ground] | None] = {s0: None}
        gbest = {s0: 0.0}
        n = 0
        while openq and n < max_expansions:
            _, _, g, s = heapq.heappop(openq)
            if g > gbest.get(s, float("inf")):
                continue
            n += 1
            if s >= G:
                out: list[tuple[str, tuple[str, ...]]] = []
                cur = s
                while parent[cur] is not None:
                    prev, a = parent[cur]  # type: ignore[misc]
                    out.append((a.name, a.args))
                    cur = prev
                return out[::-1]
            for a in acts:
                if a.pre <= s:
                    s2 = (s - a.delete) | a.add
                    g2 = g + a.cost
                    if g2 < gbest.get(s2, float("inf")):
                        gbest[s2] = g2
                        parent[s2] = (s, a)
                        h = self._h_add(s2, G, acts)
                        if h < float("inf"):
                            heapq.heappush(openq, (g2 + h, next(tie), g2, s2))
        return None


def household_domain() -> Domain:
    """移动操作的标准域：去某地、抓、放到台面、放进容器（容器可以被搬运：放进碗后搬碗，里面的东西跟着走）。"""
    return Domain(
        [
            Action(
                "goto",
                ("?from", "?to"),
                pre={"robot_at ?from"},
                add={"robot_at ?to"},
                delete={"robot_at ?from"},
                types=("place", "place"),
            ),
            Action(
                "pick",
                ("?o", "?p"),
                pre={"handempty", "robot_at ?p", "on ?o ?p", "clear ?o"},
                add={"holding ?o"},
                delete={"handempty", "on ?o ?p"},
                types=("obj", "place"),
            ),
            Action(
                "place",
                ("?o", "?p"),
                pre={"holding ?o", "robot_at ?p"},
                add={"on ?o ?p", "handempty"},
                delete={"holding ?o"},
                types=("obj", "place"),
            ),
            Action(
                "put_in",
                ("?o", "?c", "?p"),
                pre={"holding ?o", "robot_at ?p", "on ?c ?p", "container ?c"},
                add={"in ?o ?c", "handempty"},
                delete={"holding ?o"},
                types=("obj", "obj", "place"),
            ),
        ]
    )
