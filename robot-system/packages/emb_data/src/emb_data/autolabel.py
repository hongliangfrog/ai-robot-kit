"""自动标注（数据闭环 D6）：从遥测 / 片段事件里推断结果、失败类型、技能分段与关键帧，并给出置信度。

机器人任务的结果大多"自带标签"：服务知道任务成功还是失败、错误码是什么。自动标注把这些整理成训练可用的标签：

- `outcome`：succeeded / failed / cancelled / unknown，来源 `service`（高置信）或 `heuristic`（低置信）；
- `segments`：按技能事件切分（navigate / pick / place ……），每段起止时刻与结果；
- `keyframes`：夹爪闭合 / 张开时刻（关节流中夹爪位置的跳变），抓取示教的关键帧；
- `confidence`：服务给出结果 → 0.95；只有启发式（夹爪最后闭合且没有失败事件）→ 0.6；矛盾（服务成功但事件有 drop）→ 0.3；
- 置信度低于阈值的进入人工审核队列（`review`）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Labels:
    outcome: str = "unknown"
    error_code: str = ""
    source: str = "heuristic"
    confidence: float = 0.0
    segments: list[dict[str, Any]] = field(default_factory=list)
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    instruction: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def gripper_keyframes(
    t: np.ndarray, gripper: np.ndarray, jump: float = 0.3
) -> list[dict[str, Any]]:
    """夹爪位置的阶跃：由开到合（grasp）/ 由合到开（release）。按 `jump` 的平滑差分检测。"""
    g = np.asarray(gripper, float)
    if len(g) < 5:
        return []
    k = 3
    # 边缘用端点值填充再平滑：np.convolve(mode="same") 在两端补 0，会在首尾制造假的"闭合 / 张开"阶跃
    pad = np.concatenate([np.full(k // 2, g[0]), g, np.full(k // 2, g[-1])])
    sm = np.convolve(pad, np.ones(k) / k, mode="valid")
    d = np.diff(sm)
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(d):
        if abs(d[i]) * k > jump * 0.5:
            j = i
            while j < len(d) and np.sign(d[j]) == np.sign(d[i]) and abs(d[j]) > 1e-6:
                j += 1
            total = float(sm[min(j, len(sm) - 1)] - sm[i])
            if abs(total) >= jump:
                out.append(
                    {"t": float(t[min(j, len(t) - 1)]), "kind": "grasp" if total < 0 else "release"}
                )
            i = j + 1
        else:
            i += 1
    return out


def label_events(
    events: Sequence[Mapping[str, Any]],
    joints: Sequence[tuple[float, Any]] = (),
    gripper_index: int = -1,
) -> Labels:
    lab = Labels()
    seg_open: dict[str, float] = {}
    drop = False
    for ev in events:
        k = str(ev.get("kind", ev.get("event", "")))
        t = float(ev.get("t", 0.0))
        if k == "task_started":
            lab.instruction = str(ev.get("instruction", ""))
        elif k in ("skill_start",):
            seg_open[str(ev.get("skill"))] = t
        elif k in ("skill", "skill_end"):
            name = str(ev.get("skill", ev.get("name", "")))
            lab.segments.append(
                {
                    "skill": name,
                    "t0": seg_open.pop(name, t),
                    "t1": t,
                    "ok": bool(ev.get("ok", ev.get("status") == "succeeded")),
                }
            )
        elif k == "recovery" and ev.get("name") == "drop_detected":
            drop = True
        elif k == "task_finished":
            lab.outcome = str(ev.get("status", "unknown"))
            lab.error_code = str((ev.get("explanation") or {}).get("code", ""))
            lab.source = "service"
    if joints and gripper_index != 0:
        t = np.array([tt for tt, _ in joints], float)
        g = np.array([np.asarray(v, float).reshape(-1)[gripper_index] for _, v in joints])
        lab.keyframes = gripper_keyframes(t, g)
    if lab.source == "service":
        lab.confidence = 0.95
        if lab.outcome == "succeeded" and drop:
            lab.confidence = 0.3  # 矛盾：成功了但途中检测到掉落 → 人工看
    else:
        grasped = any(k["kind"] == "grasp" for k in lab.keyframes)
        released = any(k["kind"] == "release" for k in lab.keyframes)
        if grasped and released and not drop:
            lab.outcome, lab.confidence = "succeeded", 0.6
        elif grasped and not released:
            lab.outcome, lab.confidence = "unknown", 0.4
        else:
            lab.confidence = 0.2
    return lab
