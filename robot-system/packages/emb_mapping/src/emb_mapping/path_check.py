"""路径有效性检查（控制导航待办 P4，Nav2 IsPathValid）：剩余路径是否被新障碍挡住。

    bad = first_blocked(path, cost_fn, lethal=253, step=0.05, skip_m=0.0)

沿折线按 `step` 采样，返回第一个代价 ≥ `lethal` 的采样点离起点的弧长（没有 → None）。
`skip_m`：跳过机器人脚下一小段（机器人自身附近的代价可能因定位噪声偏高）。
`max_check_m`：只检查前方一段（局部代价地图窗口外的点代价为"未知"，不作为阻挡依据时应截断）。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence


def first_blocked(
    path: Sequence[Sequence[float]],
    cost_fn: Callable[[float, float], int],
    lethal: int = 253,
    step: float = 0.05,
    skip_m: float = 0.0,
    max_check_m: float = math.inf,
    unknown: int | None = 255,
) -> float | None:
    s = 0.0
    for a, b in zip(path, path[1:]):
        ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
        L = math.hypot(bx - ax, by - ay)
        n = max(1, int(math.ceil(L / step)))
        for k in range(n + 1):
            d = s + L * k / n
            if d < skip_m:
                continue
            if d > max_check_m:
                return None
            t = k / n
            c = cost_fn(ax + t * (bx - ax), ay + t * (by - ay))
            if unknown is not None and c == unknown:
                continue
            if c >= lethal:
                return d
        s += L
    return None
