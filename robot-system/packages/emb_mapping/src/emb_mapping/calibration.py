"""外参 / 传感器标定（SLAM 方案 S10）。

- `hand_eye(A_list, B_list)`：手眼标定 AX = XB（Tsai-Lenz 1989 / Park-Martin 1994 的旋转-平移分步法）。
  眼在手上：A = 手臂末端相邻两次的相对运动，B = 相机观测标定板的相对运动，X = T_tcp_cam；
  眼在手外（头部相机看手）：同一公式，A 取 T_base_tcp，B 取 T_cam_board 的逆；
- `lidar_to_base_yaw_offset(odom_rel, icp_rel)`：激光安装偏角（激光系与底盘系的 yaw 差 + 平移），
  用"底盘里程计的相对运动 vs 激光 ICP 的相对运动"做 2D 的 AX = XB（纯转动段确定平移）；
- `wheel_odometry_scale(odom_dist, truth_dist)`：轮径 / 轮距比例（最小二乘，给出左右轮修正）；
- `camera_imu_delay`：见 `time_sync.estimate_delay`（相机光流角速度 vs 陀螺仪）。

全部返回残差，残差超阈值时标定结果不应写入配置（工具层检查）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from emb_core.types import Pose2D


def _log_so3(R: np.ndarray) -> np.ndarray:
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


def _exp_so3(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def hand_eye(
    A_list: Sequence[np.ndarray], B_list: Sequence[np.ndarray]
) -> tuple[np.ndarray, float, float]:
    """求 X（4×4），使 A_i X ≈ X B_i。返回 (X, 旋转残差 rad, 平移残差 m)。至少 3 组不共轴的运动。"""
    if len(A_list) < 3 or len(A_list) != len(B_list):
        raise ValueError("手眼标定至少需要 3 组相对运动，且 A / B 数量一致")
    # 旋转：Park-Martin，M = Σ β α^T，R = (MᵀM)^{-1/2} Mᵀ
    M = np.zeros((3, 3))
    for A, B in zip(A_list, B_list):
        M += np.outer(_log_so3(B[:3, :3]), _log_so3(A[:3, :3]))
    U, S, Vt = np.linalg.svd(M.T @ M)
    inv_sqrt = U @ np.diag(1.0 / np.sqrt(np.maximum(S, 1e-12))) @ Vt
    R = inv_sqrt @ M.T
    if np.linalg.det(R) < 0:
        U2, _, Vt2 = np.linalg.svd(R)
        R = U2 @ np.diag([1, 1, -1]) @ Vt2
    # 平移：(R_A − I) t = R t_B − t_A 堆叠最小二乘
    C = np.vstack([A[:3, :3] - np.eye(3) for A in A_list])
    d = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in zip(A_list, B_list)])
    t, *_ = np.linalg.lstsq(C, d, rcond=None)
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, t
    rot_err = float(
        np.mean(
            [
                np.linalg.norm(_log_so3((A[:3, :3] @ R).T @ (R @ B[:3, :3])))
                for A, B in zip(A_list, B_list)
            ]
        )
    )
    tr_err = float(
        np.mean([np.linalg.norm((A @ X)[:3, 3] - (X @ B)[:3, 3]) for A, B in zip(A_list, B_list)])
    )
    return X, rot_err, tr_err


def lidar_extrinsic_2d(
    odom_rel: Sequence[Pose2D], icp_rel: Sequence[Pose2D]
) -> tuple[Pose2D, float]:
    """底盘相对运动 A_i（里程计）与激光相对运动 B_i（ICP）：求 T_base_lidar = X，A X = X B（平面）。

    偏角：对纯平移段，平移方向差 = 安装偏角；平移：对有转动的段解线性方程。返回 (X, 平移残差)。
    """
    if len(odom_rel) < 3:
        raise ValueError("至少 3 段运动（含直行和原地转）")
    # 偏角：A 与 B 的平移方向（机体系）之差，按平移长度加权的圆均值
    s = c = 0.0
    for a, b in zip(odom_rel, icp_rel):
        la, lb = math.hypot(a.x_m, a.y_m), math.hypot(b.x_m, b.y_m)
        if la > 0.05 and lb > 0.05 and abs(a.yaw_rad) < 0.05:
            d = math.atan2(a.y_m, a.x_m) - math.atan2(b.y_m, b.x_m)
            s += la * math.sin(d)
            c += la * math.cos(d)
    yaw = math.atan2(s, c) if (s or c) else 0.0
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[cy, -sy], [sy, cy]])
    rows, rhs = [], []
    for a, b in zip(odom_rel, icp_rel):
        ca, sa = math.cos(a.yaw_rad), math.sin(a.yaw_rad)
        Ra = np.array([[ca, -sa], [sa, ca]])
        # R_A t_X + t_A = R_X t_B + t_X  →  (R_A − I) t_X = R_X t_B − t_A
        rows.append(Ra - np.eye(2))
        rhs.append(Rx @ np.array([b.x_m, b.y_m]) - np.array([a.x_m, a.y_m]))
    A = np.vstack(rows)
    y = np.concatenate(rhs)
    t, *_ = np.linalg.lstsq(A, y, rcond=None)
    if np.linalg.matrix_rank(A) < 2:
        t = np.zeros(2)  # 没有转动段：平移不可观，保持 0（工具层提示补原地转）
    res = float(np.sqrt(np.mean((A @ t - y) ** 2)))
    return Pose2D(float(t[0]), float(t[1]), yaw), res


def wheel_odometry_scale(
    odom: Sequence[tuple[float, float]], truth: Sequence[tuple[float, float]]
) -> tuple[float, float]:
    """(odom 距离, odom 转角) vs (真值距离, 真值转角) → (距离比例, 转角比例)：乘到轮径 / 轮距配置上。"""
    o = np.asarray(odom, float)
    g = np.asarray(truth, float)
    sd = float(o[:, 0] @ g[:, 0] / max(o[:, 0] @ o[:, 0], 1e-12))
    sa = float(o[:, 1] @ g[:, 1] / max(o[:, 1] @ o[:, 1], 1e-12))
    return sd, sa


def exp_so3(w: np.ndarray) -> np.ndarray:
    return _exp_so3(np.asarray(w, float))
