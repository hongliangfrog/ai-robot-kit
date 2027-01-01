"""三维刚体变换。

约定：
- 四元数顺序为 (x, y, z, w)，与 ROS / Eigen 存储顺序一致；内部保证 w >= 0。
- RPY 为固定轴 X-Y-Z 顺序（URDF 约定）：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。
- 变换命名 T_<目标>_<源>，`T_a_b.apply(p_b) = p_a`，`T_a_b @ T_b_c = T_a_c`。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.errors import ValidationError
from emb_core.types import FloatArray, as_vector


def skew(v: Sequence[float] | FloatArray) -> FloatArray:
    """反对称矩阵 [v]x。"""
    x, y, z = (float(c) for c in v)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def rot_x(angle_rad: float) -> FloatArray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(angle_rad: float) -> FloatArray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(angle_rad: float) -> FloatArray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rpy_to_matrix(roll_rad: float, pitch_rad: float, yaw_rad: float) -> FloatArray:
    """URDF 约定的 RPY 转旋转矩阵。"""
    return rot_z(yaw_rad) @ rot_y(pitch_rad) @ rot_x(roll_rad)


def matrix_to_rpy(rot: FloatArray) -> tuple[float, float, float]:
    """旋转矩阵转 RPY（URDF 约定）。万向锁时 roll 取 0。"""
    r = np.asarray(rot, dtype=np.float64)
    sy = -r[2, 0]
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(sy) < 1.0 - 1e-9:
        roll = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(r[1, 0], r[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-r[0, 1], r[1, 1])
    return roll, pitch, yaw


def axis_angle_to_matrix(axis: Sequence[float] | FloatArray, angle_rad: float) -> FloatArray:
    """轴角转旋转矩阵（Rodrigues 公式）。轴会被归一化。"""
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(a))
    if norm < 1e-12:
        raise ValidationError("旋转轴长度为零")
    a = a / norm
    k = skew(a)
    return np.eye(3) + math.sin(angle_rad) * k + (1.0 - math.cos(angle_rad)) * (k @ k)


def so3_log(rot: FloatArray) -> FloatArray:
    """SO(3) 对数映射，返回旋转向量（轴 * 角，弧度）。"""
    r = np.asarray(rot, dtype=np.float64)
    cos_theta = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2.0
    if math.pi - theta < 1e-6:
        # 接近 180°：从 (R + I) / 2 = a a^T 取最大对角元所在列
        m = (r + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(m)))
        axis = m[:, i] / math.sqrt(max(m[i, i], 1e-12))
        return axis / float(np.linalg.norm(axis)) * theta
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return w * (theta / (2.0 * math.sin(theta)))


def rotation_angle_rad(rot: FloatArray) -> float:
    """旋转矩阵对应的旋转角（弧度，[0, pi]）。"""
    return float(np.linalg.norm(so3_log(rot)))


def quat_to_matrix(q_xyzw: Sequence[float] | FloatArray) -> FloatArray:
    """四元数 (x, y, z, w) 转旋转矩阵。输入会被归一化。"""
    q = np.asarray(q_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValidationError("四元数长度为零")
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat(rot: FloatArray) -> FloatArray:
    """旋转矩阵转四元数 (x, y, z, w)，保证 w >= 0。"""
    r = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(r))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= float(np.linalg.norm(q))
    if q[3] < 0:
        q = -q
    return q


@dataclass(frozen=True)
class Transform:
    """SE(3) 刚体变换。"""

    rotation: FloatArray
    translation_m: FloatArray

    def __post_init__(self) -> None:
        rot = np.array(self.rotation, dtype=np.float64, copy=True)
        if rot.shape != (3, 3):
            raise ValidationError(f"rotation 形状应为 (3, 3)，实际 {rot.shape}")
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-6) or np.linalg.det(rot) < 0:
            raise ValidationError("rotation 不是合法旋转矩阵")
        rot.setflags(write=False)
        object.__setattr__(self, "rotation", rot)
        object.__setattr__(self, "translation_m", as_vector(self.translation_m, "translation_m", 3))

    @staticmethod
    def identity() -> Transform:
        return Transform(np.eye(3), np.zeros(3))

    @staticmethod
    def from_matrix(mat: FloatArray) -> Transform:
        m = np.asarray(mat, dtype=np.float64)
        if m.shape != (4, 4):
            raise ValidationError(f"齐次矩阵形状应为 (4, 4)，实际 {m.shape}")
        return Transform(m[:3, :3], m[:3, 3])

    @staticmethod
    def from_xyz_rpy(
        xyz_m: Sequence[float] | FloatArray, rpy_rad: Sequence[float] | FloatArray
    ) -> Transform:
        r, p, y = (float(v) for v in rpy_rad)
        return Transform(rpy_to_matrix(r, p, y), np.asarray(xyz_m, dtype=np.float64))

    @staticmethod
    def from_quat(
        xyz_m: Sequence[float] | FloatArray, q_xyzw: Sequence[float] | FloatArray
    ) -> Transform:
        return Transform(quat_to_matrix(q_xyzw), np.asarray(xyz_m, dtype=np.float64))

    def matrix(self) -> FloatArray:
        m = np.eye(4)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.translation_m
        return m

    def quat_xyzw(self) -> FloatArray:
        return matrix_to_quat(self.rotation)

    def inverse(self) -> Transform:
        rt = self.rotation.T
        return Transform(rt, -rt @ self.translation_m)

    def __matmul__(self, other: Transform) -> Transform:
        return Transform(
            self.rotation @ other.rotation,
            self.rotation @ other.translation_m + self.translation_m,
        )

    def apply(self, points: FloatArray) -> FloatArray:
        """变换点：输入 (3,) 或 (N, 3)。"""
        p = np.asarray(points, dtype=np.float64)
        if p.shape == (3,):
            return self.rotation @ p + self.translation_m
        if p.ndim == 2 and p.shape[1] == 3:
            return p @ self.rotation.T + self.translation_m
        raise ValidationError(f"点的形状应为 (3,) 或 (N, 3)，实际 {p.shape}")
