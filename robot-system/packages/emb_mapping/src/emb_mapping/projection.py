"""检测框 + 深度 + 相机位姿 → 地图坐标（方案 0.6.4"物体定位"）。

    p_cam = depth · K^-1 · [u, v, 1]^T      （相机光学坐标系：x 右、y 下、z 前）
    p_map = T_map_cam · p_cam

深度取检测框中心区域（`roi_fraction`）内有效深度的中位数，对边缘和噪声更稳健。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from emb_core.errors import ValidationError
from emb_core.geometry import Transform
from emb_core.interfaces import Detection
from emb_core.types import CameraFrame, CameraIntrinsics, FloatArray


def backproject(u: float, v: float, depth_m: float, K: CameraIntrinsics) -> FloatArray:
    """像素 + 深度 → 相机坐标系的 3D 点。"""
    if depth_m <= 0:
        raise ValidationError("深度必须为正")
    return np.array([(u - K.cx) / K.fx * depth_m, (v - K.cy) / K.fy * depth_m, depth_m])


def project(p_cam: FloatArray, K: CameraIntrinsics) -> tuple[float, float] | None:
    """相机坐标系点 → 像素；在相机后方返回 None。"""
    x, y, z = (float(c) for c in p_cam)
    if z <= 1e-6:
        return None
    return K.fx * x / z + K.cx, K.fy * y / z + K.cy


def box_depth_m(
    depth: np.ndarray, box_xyxy: Sequence[float], roi_fraction: float = 0.5
) -> float | None:
    """检测框中心区域的有效深度中位数；没有有效深度返回 None。"""
    h, w = depth.shape
    x0, y0, x1, y1 = box_xyxy
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) * roi_fraction / 2.0, (y1 - y0) * roi_fraction / 2.0
    c0, c1 = max(0, int(np.floor(cx - hw))), min(w, int(np.ceil(cx + hw)) + 1)
    r0, r1 = max(0, int(np.floor(cy - hh))), min(h, int(np.ceil(cy + hh)) + 1)
    roi = depth[r0:r1, c0:c1]
    valid = roi[np.isfinite(roi) & (roi > 0)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def mask_to_map(
    det: Detection,
    frame: CameraFrame,
    T_map_cam: Transform,
    min_points: int = 8,
    max_points: int = 2000,
    trim_percent: float = 5.0,
) -> FloatArray | None:
    """实例掩码 + 深度 → 点云 → 地图坐标下的物体中心（点云包围盒中心，按百分位裁掉离群点）。

    比"框中心取深度"稳健：框被遮挡截断、框中心落在背景上时仍然准确。没有掩码 / 深度 / 内参时返回 None。
    包围盒中心而不是均值：只看到物体朝向相机的几个面时，均值偏向可见面，包围盒中心更接近几何中心。
    """
    if det.mask is None or frame.depth_m is None or frame.intrinsics is None:
        return None
    depth = np.asarray(frame.depth_m)
    mask = np.asarray(det.mask, dtype=bool)
    if mask.shape != depth.shape:
        raise ValidationError(f"掩码形状 {mask.shape} 与深度图 {depth.shape} 不一致")
    vs, us = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if vs.size < min_points:
        return None
    if vs.size > max_points:
        idx = np.linspace(0, vs.size - 1, max_points).astype(np.int64)
        vs, us = vs[idx], us[idx]
    K = frame.intrinsics
    z = depth[vs, us].astype(np.float64)
    pts_cam = np.stack([(us + 0.5 - K.cx) / K.fx * z, (vs + 0.5 - K.cy) / K.fy * z, z], axis=1)
    R, t = T_map_cam.rotation, T_map_cam.translation_m
    pts = pts_cam @ np.asarray(R).T + np.asarray(t)
    lo = np.percentile(pts, trim_percent, axis=0)
    hi = np.percentile(pts, 100.0 - trim_percent, axis=0)
    return np.asarray((lo + hi) / 2.0)


def detection_to_map(
    det: Detection, frame: CameraFrame, T_map_cam: Transform, roi_fraction: float = 0.5
) -> FloatArray | None:
    """把一个检测结果定位到地图坐标系；缺少深度 / 内参或深度无效时返回 None。"""
    if frame.depth_m is None or frame.intrinsics is None:
        return None
    d = box_depth_m(np.asarray(frame.depth_m), det.box_xyxy, roi_fraction)
    if d is None:
        return None
    x0, y0, x1, y1 = det.box_xyxy
    p_cam = backproject((x0 + x1) / 2.0, (y0 + y1) / 2.0, d, frame.intrinsics)
    return T_map_cam.apply(p_cam)


def make_visibility_check(
    T_map_cam: Transform,
    K: CameraIntrinsics,
    depth: np.ndarray | None = None,
    max_range_m: float = 3.0,
    occlusion_margin_m: float = 0.1,
    border_px: float = 5.0,
) -> object:
    """返回 `is_visible(p_map) -> bool`，供 `ObjectMap.visible_candidates` 使用。

    在视野内（留边 `border_px`）、距离不超过 `max_range_m`，且（有深度时）没有被更近的表面遮挡。
    """
    T_cam_map = T_map_cam.inverse()

    def is_visible(p_map: FloatArray) -> bool:
        p_cam = T_cam_map.apply(np.asarray(p_map, dtype=np.float64))
        uv = project(p_cam, K)
        if uv is None or p_cam[2] > max_range_m:
            return False
        u, v = uv
        if not (border_px <= u < K.width - border_px and border_px <= v < K.height - border_px):
            return False
        if depth is not None:
            z = float(depth[int(v), int(u)])
            if z > 0 and z < p_cam[2] - occlusion_margin_m:
                return False
        return True

    return is_visible
