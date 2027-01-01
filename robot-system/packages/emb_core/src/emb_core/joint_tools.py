"""关节级工具（迭代 v57 ~ v58）：限位余量、命名姿态检查、可操作度 / 条件数。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def limit_margin(spec: Any, q: Sequence[float]) -> np.ndarray:
    """各关节距最近限位的余量（rad，负值 = 越限）。"""
    qv = np.asarray(q, float)
    lo = np.array([j.lower for j in spec.arm_joints])
    hi = np.array([j.upper for j in spec.arm_joints])
    out: np.ndarray = np.minimum(qv - lo, hi - qv)
    return out


def check_poses(
    spec: Any, poses: Mapping[str, Sequence[float]], min_margin: float = 0.05
) -> list[str]:
    """批量检查命名姿态：维度正确、每个关节距限位 ≥ `min_margin`。返回问题列表。"""
    out = []
    n = len(spec.arm_joints)
    for name, q in poses.items():
        if len(q) != n:
            out.append(f"{name}：应有 {n} 个关节角，实际 {len(q)}")
            continue
        m = limit_margin(spec, q)
        bad = [spec.arm_joints[i].name for i in np.nonzero(m < min_margin)[0]]
        if bad:
            out.append(f"{name}：{bad} 距限位不足 {min_margin} rad（{np.round(m, 3).tolist()}）")
    return out


def position_jacobian(chain: Any, q: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    qv = np.asarray(q, float)
    p0 = chain.forward(qv).translation_m
    J = np.zeros((3, len(qv)))
    for i in range(len(qv)):
        dq = qv.copy()
        dq[i] += eps
        J[:, i] = (chain.forward(dq).translation_m - p0) / eps
    return J


def manipulability(chain: Any, q: Sequence[float]) -> float:
    """Yoshikawa 可操作度 √det(J Jᵀ)（位置部分）。接近 0 = 接近奇异位形。"""
    J = position_jacobian(chain, q)
    return float(np.sqrt(max(0.0, np.linalg.det(J @ J.T))))


def condition_number(chain: Any, q: Sequence[float]) -> float:
    """位置雅可比条件数（最大 / 最小奇异值）；奇异时为 inf。"""
    s = np.linalg.svd(position_jacobian(chain, q), compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")
