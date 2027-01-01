"""传感器几何（迭代 v59 ~ v63）：由硬件描述计算相机视场覆盖、激光盲区、激光自遮挡、外参偏差。

坐标：底盘系（x 前 y 左 z 上）。相机模型：针孔，竖直视场 `fovy_deg`，宽高比 width / height。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _head_camera_frame(spec: Any) -> tuple[np.ndarray, np.ndarray]:
    """头部相机位置与旋转（列：前、左、上，底盘系）。下俯 pitch 绕 y 轴。"""
    pos, pitch = spec.head_camera_pose()
    c, s = math.cos(pitch), math.sin(pitch)
    fwd = np.array([c, 0.0, -s])
    left = np.array([0.0, 1.0, 0.0])
    up = np.cross(fwd, left)
    return np.asarray(pos, float), np.stack([fwd, left, up], axis=1)


def camera_covers(spec: Any, points: Any) -> np.ndarray:
    """底盘系点是否在头部相机视场内且在深度量程内。返回布尔数组。"""
    cam = spec.raw["head"]["camera"]
    pos, R = _head_camera_frame(spec)
    p = np.atleast_2d(np.asarray(points, float)) - pos
    local = p @ R  # [前, 左, 上]
    depth = local[:, 0]
    tan_v = math.tan(math.radians(float(cam["fovy_deg"])) / 2)
    tan_h = tan_v * float(cam["width"]) / float(cam["height"])
    dmin, dmax = (float(v) for v in cam["depth_range_m"])
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (
            (depth > 0)
            & (np.abs(local[:, 1] / depth) <= tan_h)
            & (np.abs(local[:, 2] / depth) <= tan_v)
        )
    rng = np.linalg.norm(p, axis=1)
    out: np.ndarray = ok & (rng >= dmin) & (rng <= dmax)
    return out


def table_coverage(
    spec: Any, height_m: float, x_max: float = 2.0, step: float = 0.01
) -> tuple[float, float] | None:
    """台面高度 `height_m` 上、底盘正前方（y = 0）头部相机能看到的前向距离区间 [x_near, x_far]；看不到返回 None。"""
    xs = np.arange(0.0, x_max, step)
    pts = np.stack([xs, np.zeros_like(xs), np.full_like(xs, height_m)], axis=1)
    ok = camera_covers(spec, pts)
    if not ok.any():
        return None
    return float(xs[ok].min()), float(xs[ok].max())


def lidar_blind_height(spec: Any) -> tuple[float, float]:
    """激光平面以下的盲区：[地面, 激光高度]（这个高度范围内比激光平面矮的障碍看不到）。"""
    return 0.0, float(spec.raw["base"]["lidar"]["z_m"])


def lidar_self_occlusion(
    spec: Any, range_m: float = 0.6, step_deg: float = 1.0
) -> list[tuple[float, float]]:
    """机器人自身结构在激光平面上遮挡的方位区间（度，机体系 0 = 前，逆时针为正，范围 (−180, 180]）。

    只考虑与激光平面相交的结构：躯干盒（若躯干底面低于激光高度）与底盘壳体上方凸起不计（壳体是激光安装面）。
    本结构激光在底盘壳体内部 0.25 m、躯干底面 0.32 m 在其上方 → 通常无自遮挡（返回空）；
    真机若把激光装在壳体顶面之上，这里给出躯干遮挡的角度。
    """
    ld, t = spec.raw["base"]["lidar"], spec.raw["torso"]
    z = float(ld["z_m"])
    tz0 = float(t["mount_z_m"])
    tz1 = tz0 + float(t["size_m"][2])
    if not tz0 <= z <= tz1:
        return []
    sx, sy = float(t["size_m"][0]), float(t["size_m"][1])
    cx = float(t["offset_x_m"]) - float(ld["x_m"])
    cy = -float(ld["y_m"])
    if abs(cx) <= sx / 2 and abs(cy) <= sy / 2:
        return [(-180.0, 180.0)]  # 激光在躯干内部：全遮挡（结构错误）
    blocked = []
    for d in np.arange(-180.0 + step_deg, 180.0 + 1e-9, step_deg):
        a = math.radians(float(d))
        hit = False
        for r in np.linspace(0.02, range_m, 60):
            x, y = r * math.cos(a), r * math.sin(a)
            if abs(x - cx) <= sx / 2 and abs(y - cy) <= sy / 2:
                hit = True
                break
        blocked.append((float(d), hit))
    out: list[tuple[float, float]] = []
    start = None
    for d, h in blocked:
        if h and start is None:
            start = d
        if not h and start is not None:
            out.append((start, d - step_deg))
            start = None
    if start is not None:
        out.append((start, 180.0))
    # 跨 ±180° 的区间合并成一个（start > end 表示跨越后方）
    if len(out) >= 2 and out[0][0] <= -180.0 + step_deg + 1e-9 and out[-1][1] >= 180.0 - 1e-9:
        out = [(out[-1][0], out[0][1])] + out[1:-1]
    return out


def _as4(T: Any) -> np.ndarray:
    if hasattr(T, "rotation") and hasattr(T, "translation_m"):
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = T.rotation, T.translation_m
        return m
    return np.asarray(T, float)


def extrinsic_deviation(nominal: Any, measured: Any) -> tuple[float, float]:
    """两个外参（4×4 矩阵或 `Transform`）之间的平移偏差（m）与旋转偏差（度）。"""
    A, B = _as4(nominal), _as4(measured)
    dt = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    Rd = A[:3, :3].T @ B[:3, :3]
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(Rd)) - 1) / 2))))
    return dt, ang
