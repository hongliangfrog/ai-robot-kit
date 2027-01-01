"""线性分配（匈牙利算法 / Kuhn-Munkres）：跟踪关联、多机器人任务分配共用（emb_core：所有层都能依赖）。"""

from __future__ import annotations

import numpy as np


def hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """最小代价匹配。矩形矩阵补齐为方阵；`inf` 表示不可匹配（结果中不出现）。O(n³)。返回 [(行, 列)]（按行排序）。"""
    C = np.asarray(cost, float)
    if C.size == 0:
        return []
    n_r, n_c = C.shape
    n = max(n_r, n_c)
    fin = np.isfinite(C)
    big = (float(np.abs(C[fin]).max()) if fin.any() else 0.0) * n * 10 + 1e6
    M = np.full((n, n), big)
    M[:n_r, :n_c] = np.where(fin, C, big)
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, int)  # p[j]：第 j 列匹配的行（1 基，0 = 未匹配）
    way = np.zeros(n + 1, int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = np.inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = M[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = []
    for j in range(1, n + 1):
        i = p[j] - 1
        if 0 <= i < n_r and j - 1 < n_c and fin[i, j - 1]:
            out.append((int(i), int(j - 1)))
    return sorted(out)
