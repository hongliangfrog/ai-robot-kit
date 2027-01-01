"""双臂之间的最小距离（迭代 v54）：连杆近似为胶囊（线段 + 半径），线段间最近距离减去半径和。

    d = arm_min_distance(spec, q_left, q_right)     # 米；< 0 表示穿透
    ok = d > margin

用于双臂同时运动的规划校验与安全监督复核（比网格碰撞检测快，保守近似）。
"""

from __future__ import annotations

from typing import Any

import numpy as np


def segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """两条线段 [p1, q1] 与 [p2, q2] 之间的最近距离（Ericson《Real-Time Collision Detection》§5.1.9）。"""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, min(1.0, max(0.0, f / e))
    else:
        c = float(d1 @ r)
        if e <= eps:
            s, t = min(1.0, max(0.0, -c / a)), 0.0
        else:
            b = float(d1 @ d2)
            den = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / den)) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, min(1.0, max(0.0, -c / a))
            elif t > 1:
                t, s = 1.0, min(1.0, max(0.0, (b - c) / a))
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def arm_capsules(spec: Any, side: str, q: Any) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """臂的胶囊列表（底盘系）：相邻关节原点之间一段，最后一段到 TCP；半径取硬件描述里该连杆的半径（缺省 2 cm）。"""
    from emb_core.geometry import Transform
    from emb_core.kinematics import KinematicChain

    chain = spec.arm_chain(side, from_chassis=True)
    qv = np.asarray(q, float)
    pts = []
    for i in range(1, chain.num_joints + 1):
        sub = KinematicChain("sub", chain.joints[:i], Transform.identity())
        pts.append(sub.forward(qv[:i]).translation_m)
    pts.append(chain.forward(qv).translation_m)
    caps = []
    for i in range(len(pts) - 1):
        name = spec.arm_joints[min(i, len(spec.arm_joints) - 1)].name
        ls = spec.arm_links.get(name)
        r = ls.radius_m if ls is not None and ls.radius_m > 0 else 0.02
        caps.append((pts[i], pts[i + 1], r))
    return caps


def arm_min_distance(spec: Any, q_left: Any, q_right: Any) -> float:
    """两臂之间的最小表面距离（米，负值 = 穿透）。"""
    best = np.inf
    for p1, q1, r1 in arm_capsules(spec, "left", q_left):
        for p2, q2, r2 in arm_capsules(spec, "right", q_right):
            best = min(best, segment_distance(p1, q1, p2, q2) - r1 - r2)
    return float(best)
