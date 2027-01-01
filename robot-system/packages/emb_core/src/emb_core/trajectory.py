"""笛卡尔空间与关节空间的轨迹插值（脚本专家、经典基线使用）。

- 位置：直线插值；姿态：四元数 slerp。
- 时间参数化：五次多项式 s(τ) = 10τ³ - 15τ⁴ + 6τ⁵，起止速度和加速度为零，避免冲击。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from emb_core.errors import ValidationError
from emb_core.geometry import Transform, matrix_to_quat, quat_to_matrix
from emb_core.types import FloatArray


def min_jerk(tau: float) -> float:
    """五次多项式时间缩放：tau ∈ [0, 1] → s ∈ [0, 1]。"""
    t = min(1.0, max(0.0, float(tau)))
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def slerp(q0: FloatArray, q1: FloatArray, s: float) -> FloatArray:
    """四元数 (x, y, z, w) 球面线性插值，走短弧。"""
    a = np.asarray(q0, dtype=np.float64) / np.linalg.norm(q0)
    b = np.asarray(q1, dtype=np.float64) / np.linalg.norm(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:  # 接近时退化为线性插值，避免除零
        out = a + s * (b - a)
        return np.asarray(out / np.linalg.norm(out))
    theta = math.acos(dot)
    out = (math.sin((1.0 - s) * theta) * a + math.sin(s * theta) * b) / math.sin(theta)
    return np.asarray(out)


def interpolate_pose(a: Transform, b: Transform, s: float) -> Transform:
    q = slerp(a.quat_xyzw(), b.quat_xyzw(), s)
    t = (1.0 - s) * a.translation_m + s * b.translation_m
    return Transform(quat_to_matrix(q), t)


def cartesian_path(a: Transform, b: Transform, duration_s: float, dt_s: float) -> list[Transform]:
    """从 a 到 b 的笛卡尔路径（最小加加速度时间缩放），包含终点，不包含起点。"""
    if duration_s <= 0 or dt_s <= 0:
        raise ValidationError("duration_s 与 dt_s 必须为正")
    n = max(1, math.ceil(duration_s / dt_s))
    return [interpolate_pose(a, b, min_jerk(k / n)) for k in range(1, n + 1)]


def joint_path(
    q0: Sequence[float], q1: Sequence[float], duration_s: float, dt_s: float
) -> FloatArray:
    """关节空间路径 (n, dof)，最小加加速度时间缩放，包含终点，不包含起点。"""
    a, b = np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64)
    if a.shape != b.shape:
        raise ValidationError("起止关节维度不一致")
    if duration_s <= 0 or dt_s <= 0:
        raise ValidationError("duration_s 与 dt_s 必须为正")
    n = max(1, math.ceil(duration_s / dt_s))
    return np.stack([a + min_jerk(k / n) * (b - a) for k in range(1, n + 1)])


def duration_for(distance: float, max_speed: float, min_duration_s: float = 0.2) -> float:
    """按最大速度估算段时长（最小加加速度曲线峰值速度为平均速度的 1.875 倍）。"""
    if max_speed <= 0:
        raise ValidationError("max_speed 必须为正")
    return max(min_duration_s, 1.875 * abs(distance) / max_speed)


def rotation_between(a: Transform, b: Transform) -> float:
    """两个位姿的旋转角差（rad）。"""
    qa, qb = matrix_to_quat(a.rotation), matrix_to_quat(b.rotation)
    return float(2.0 * math.acos(min(1.0, abs(float(np.dot(qa, qb))))))
