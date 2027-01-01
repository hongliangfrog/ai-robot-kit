"""多机器人任务分配（产业级清单 1.7）：一个站点多台机器人时，谁做哪个任务。

- `assign(robots, tasks, cost)`：匈牙利算法求总代价最小的一对一分配（代价 = 预计到达时间 + 电量惩罚 + 能力不符 = ∞）；
  任务多于机器人时，未分配的任务留在队列，下一轮再分；
- `auction(robots, tasks, bid)`：顺序单品拍卖（去中心化、增量友好）：每个任务给出价最低的空闲机器人；
- 能力：`Robot.skills` 必须包含 `Task.required`；电量低于 `min_soc` 的不参与；
- 代价函数由调用方给出（常用：路径长度 / 速度 + 当前队列剩余时长）。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RobotInfo:
    id: str
    xy: tuple[float, float]
    soc: float = 1.0
    skills: frozenset[str] = frozenset({"navigate", "pick", "place"})
    busy_s: float = 0.0  # 当前队列预计剩余时长


@dataclass
class TaskInfo:
    id: str
    xy: tuple[float, float]
    required: frozenset[str] = frozenset({"navigate"})
    priority: int = 1
    energy_pct: float = 5.0


@dataclass
class Assignment:
    pairs: list[tuple[str, str]] = field(default_factory=list)  # (robot, task)
    unassigned: list[str] = field(default_factory=list)
    total_cost: float = 0.0


def default_cost(r: RobotInfo, t: TaskInfo, speed: float = 0.3, min_soc: float = 0.2) -> float:
    if not t.required <= r.skills:
        return math.inf
    if r.soc - t.energy_pct / 100 < min_soc:
        return math.inf
    eta = math.hypot(r.xy[0] - t.xy[0], r.xy[1] - t.xy[1]) / speed + r.busy_s
    return eta * (1.0 + (1.0 - r.soc)) / max(t.priority, 1)


def assign(
    robots: Sequence[RobotInfo],
    tasks: Sequence[TaskInfo],
    cost: Callable[[RobotInfo, TaskInfo], float] = default_cost,
) -> Assignment:
    from emb_core.assignment import hungarian

    C = (
        np.array([[cost(r, t) for t in tasks] for r in robots], float)
        if robots and tasks
        else np.zeros((0, 0))
    )
    out = Assignment()
    if C.size:
        for i, j in hungarian(C):
            if math.isfinite(C[i, j]):
                out.pairs.append((robots[i].id, tasks[j].id))
                out.total_cost += float(C[i, j])
    done = {t for _, t in out.pairs}
    out.unassigned = [t.id for t in tasks if t.id not in done]
    return out


def auction(
    robots: Sequence[RobotInfo],
    tasks: Sequence[TaskInfo],
    bid: Callable[[RobotInfo, TaskInfo], float] = default_cost,
) -> Assignment:
    free = {r.id: r for r in robots}
    out = Assignment()
    for t in sorted(tasks, key=lambda t: -t.priority):
        best, bc = None, math.inf
        for r in free.values():
            c = bid(r, t)
            if c < bc:
                best, bc = r, c
        if best is None:
            out.unassigned.append(t.id)
            continue
        out.pairs.append((best.id, t.id))
        out.total_cost += bc
        del free[best.id]
    return out
