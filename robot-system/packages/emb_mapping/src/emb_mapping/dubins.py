"""Dubins 最短路径（Hybrid A* 的解析扩展用）：只前进、最小转弯半径 r，六种字 LSL/RSR/LSR/RSL/RLR/LRL。

L, words = shortest((x0, y0, th0), (x1, y1, th1), r)
pts = sample((x0, y0, th0), words, r, step=0.05)     # [(x, y, th), ...]
"""

from __future__ import annotations

import math
from collections.abc import Sequence

TWO_PI = 2 * math.pi


def _mod(a: float) -> float:
    return a % TWO_PI


def _words(alpha: float, beta: float, d: float) -> list[tuple[str, tuple[float, float, float]]]:
    sa, sb, ca, cb = math.sin(alpha), math.sin(beta), math.cos(alpha), math.cos(beta)
    cab = math.cos(alpha - beta)
    out: list[tuple[str, tuple[float, float, float]]] = []
    # LSL
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        out.append(("LSL", (_mod(-alpha + tmp), math.sqrt(p2), _mod(beta - tmp))))
    # RSR
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        out.append(("RSR", (_mod(alpha - tmp), math.sqrt(p2), _mod(-beta + tmp))))
    # LSR
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        out.append(("LSR", (_mod(-alpha + tmp), p, _mod(-_mod(beta) + tmp))))
    # RSL
    p2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        out.append(("RSL", (_mod(alpha - tmp), p, _mod(beta - tmp))))
    # RLR
    tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(tmp) <= 1:
        p = _mod(TWO_PI - math.acos(tmp))
        t = _mod(alpha - math.atan2(ca - cb, d - sa + sb) + p / 2)
        out.append(("RLR", (t, p, _mod(alpha - beta - t + p))))
    # LRL
    tmp = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    if abs(tmp) <= 1:
        p = _mod(TWO_PI - math.acos(tmp))
        t = _mod(-alpha + math.atan2(-ca + cb, d + sa - sb) + p / 2)
        out.append(("LRL", (t, p, _mod(beta - alpha - t + p))))
    return out


def shortest(
    q0: Sequence[float], q1: Sequence[float], r: float
) -> tuple[float, tuple[str, tuple[float, float, float]]]:
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    D = math.hypot(dx, dy)
    d = D / r
    th = _mod(math.atan2(dy, dx)) if D > 1e-12 else 0.0
    alpha, beta = _mod(q0[2] - th), _mod(q1[2] - th)
    cands = _words(alpha, beta, d)
    if not cands:
        return math.inf, ("", (0.0, 0.0, 0.0))
    best = min(cands, key=lambda w: sum(w[1]))
    return sum(best[1]) * r, best


def sample(
    q0: Sequence[float], word: tuple[str, tuple[float, float, float]], r: float, step: float = 0.05
) -> list[tuple[float, float, float]]:
    x, y, th = float(q0[0]), float(q0[1]), float(q0[2])
    out = [(x, y, th)]
    kind, segs = word
    for ch, L in zip(kind, segs):
        length = L * r
        n = max(1, int(math.ceil(length / step)))
        ds = length / n
        for _ in range(n):
            if ch == "S":
                x += ds * math.cos(th)
                y += ds * math.sin(th)
            else:
                s = 1.0 if ch == "L" else -1.0
                dth = s * ds / r
                x += r * s * (math.sin(th + dth) - math.sin(th))
                y += r * s * (-math.cos(th + dth) + math.cos(th))
                th += dth
            out.append((x, y, math.atan2(math.sin(th), math.cos(th))))
    return out
