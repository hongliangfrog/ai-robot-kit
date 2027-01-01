"""本项目类型 ↔ ROS 2 标准消息（以字典表示字段，和 rosidl 消息一一对应；`node.py` 负责填进真正的消息对象）。

| 本项目 | ROS 2 |
|---|---|
| `BaseVelocity` | geometry_msgs/Twist |
| `BaseState` | nav_msgs/Odometry（pose + twist，协方差可选） |
| 激光 (angles, ranges) | sensor_msgs/LaserScan（要求等角度间隔；inf 原样传） |
| `JointState` / 字典 | sensor_msgs/JointState |
| `Transform` | geometry_msgs/TransformStamped |
| `Pose2D` | geometry_msgs/PoseStamped（z = 0，绕 z 的四元数） |
| `OccupancyGrid` | nav_msgs/OccupancyGrid（0 / 100，行主序，原点在左下） |

时间：ROS `builtin_interfaces/Time` = (sec, nanosec)；本项目用浮点秒。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from emb_core.geometry import Transform
from emb_core.types import BaseState, BaseVelocity, Pose2D


def stamp_to_ros(t: float) -> dict[str, int]:
    sec = int(math.floor(t))
    return {"sec": sec, "nanosec": int(round((t - sec) * 1e9)) % 1_000_000_000}


def stamp_from_ros(d: Mapping[str, int]) -> float:
    return float(d["sec"]) + float(d["nanosec"]) * 1e-9


def yaw_quat(yaw: float) -> dict[str, float]:
    return {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}


def quat_yaw(q: Mapping[str, float]) -> float:
    x, y, z, w = (float(q[k]) for k in ("x", "y", "z", "w"))
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def twist_from(cmd: BaseVelocity) -> dict[str, Any]:
    return {
        "linear": {"x": cmd.vx_m_s, "y": cmd.vy_m_s, "z": 0.0},
        "angular": {"x": 0.0, "y": 0.0, "z": cmd.wz_rad_s},
    }


def twist_to(msg: Mapping[str, Any], stamp: float) -> BaseVelocity:
    lin, ang = msg["linear"], msg["angular"]
    vals = [float(lin["x"]), float(lin["y"]), float(ang["z"])]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Twist 含非有限数")
    return BaseVelocity(vals[0], vals[1], vals[2], stamp)


def odometry_from(st: BaseState, frame: str = "odom", child: str = "base_link") -> dict[str, Any]:
    p = st.pose
    return {
        "header": {"stamp": stamp_to_ros(st.stamp_s), "frame_id": frame},
        "child_frame_id": child,
        "pose": {
            "pose": {
                "position": {"x": p.x_m, "y": p.y_m, "z": 0.0},
                "orientation": yaw_quat(p.yaw_rad),
            }
        },
        "twist": {"twist": twist_from(st.velocity)},
    }


def laserscan_from(
    angles: np.ndarray,
    ranges: np.ndarray,
    stamp: float,
    frame: str = "laser",
    range_min: float = 0.05,
    range_max: float = 12.0,
) -> dict[str, Any]:
    a = np.asarray(angles, float)
    r = np.asarray(ranges, float)
    if len(a) != len(r) or len(a) < 2:
        raise ValueError("角度与距离长度不一致或点数不足")
    order = np.argsort(a)
    a, r = a[order], r[order]
    inc = float(np.median(np.diff(a)))
    if inc <= 0 or float(np.max(np.abs(np.diff(a) - inc))) > 1e-3:
        raise ValueError("LaserScan 要求等角度间隔")
    return {
        "header": {"stamp": stamp_to_ros(stamp), "frame_id": frame},
        "angle_min": float(a[0]),
        "angle_max": float(a[-1]),
        "angle_increment": inc,
        "time_increment": 0.0,
        "scan_time": 0.0,
        "range_min": range_min,
        "range_max": range_max,
        "ranges": [float(x) for x in r],
        "intensities": [],
    }


def laserscan_to(msg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(msg["ranges"], float)
    a = float(msg["angle_min"]) + float(msg["angle_increment"]) * np.arange(len(r))
    lo, hi = float(msg.get("range_min", 0.0)), float(msg.get("range_max", np.inf))
    r = np.where((r < lo) | (r > hi) | ~np.isfinite(r), np.inf, r)
    return a, r


def joint_state_from(
    names: Sequence[str],
    position: Sequence[float],
    stamp: float,
    velocity: Sequence[float] | None = None,
) -> dict[str, Any]:
    if len(names) != len(position):
        raise ValueError("关节名与位置长度不一致")
    return {
        "header": {"stamp": stamp_to_ros(stamp), "frame_id": ""},
        "name": list(names),
        "position": [float(x) for x in position],
        "velocity": [float(x) for x in velocity] if velocity is not None else [],
        "effort": [],
    }


def transform_from(T: Transform, parent: str, child: str, stamp: float) -> dict[str, Any]:
    q = T.quat_xyzw()
    t = T.translation_m
    return {
        "header": {"stamp": stamp_to_ros(stamp), "frame_id": parent},
        "child_frame_id": child,
        "transform": {
            "translation": {"x": float(t[0]), "y": float(t[1]), "z": float(t[2])},
            "rotation": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])},
        },
    }


def transform_to(msg: Mapping[str, Any]) -> tuple[str, str, Transform, float]:
    tr, rot = msg["transform"]["translation"], msg["transform"]["rotation"]
    T = Transform.from_quat([tr["x"], tr["y"], tr["z"]], [rot["x"], rot["y"], rot["z"], rot["w"]])
    return (
        str(msg["header"]["frame_id"]),
        str(msg["child_frame_id"]),
        T,
        stamp_from_ros(msg["header"]["stamp"]),
    )


def pose_stamped_from(p: Pose2D, stamp: float, frame: str = "map") -> dict[str, Any]:
    return {
        "header": {"stamp": stamp_to_ros(stamp), "frame_id": frame},
        "pose": {
            "position": {"x": p.x_m, "y": p.y_m, "z": 0.0},
            "orientation": yaw_quat(p.yaw_rad),
        },
    }


def pose_stamped_to(msg: Mapping[str, Any]) -> Pose2D:
    pos = msg["pose"]["position"]
    return Pose2D(float(pos["x"]), float(pos["y"]), quat_yaw(msg["pose"]["orientation"]))


def occupancy_from(grid: Any, stamp: float, frame: str = "map") -> dict[str, Any]:
    g = np.asarray(grid.grid)
    h, w = g.shape
    return {
        "header": {"stamp": stamp_to_ros(stamp), "frame_id": frame},
        "info": {
            "resolution": float(grid.resolution_m),
            "width": int(w),
            "height": int(h),
            "origin": {
                "position": {
                    "x": float(grid.origin_xy_m[0]),
                    "y": float(grid.origin_xy_m[1]),
                    "z": 0.0,
                },
                "orientation": yaw_quat(0.0),
            },
        },
        "data": [100 if v else 0 for v in g.ravel()],
    }


def occupancy_to(msg: Mapping[str, Any], occupied: int = 65) -> Any:
    from emb_core.errors import ConfigError

    info = msg["info"]
    w, h = int(info["width"]), int(info["height"])
    data = np.asarray(msg["data"], np.int16)
    if data.size != w * h:
        raise ConfigError("OccupancyGrid 数据长度与尺寸不符")
    if abs(quat_yaw(info["origin"]["orientation"])) > 1e-6:
        raise ConfigError("只支持原点无旋转的 OccupancyGrid")
    # 未知（-1）按占据处理（保守）
    occ = ((data >= occupied) | (data < 0)).reshape(h, w).astype(np.uint8)
    return {
        "grid": occ,
        "resolution_m": float(info["resolution"]),
        "origin_xy_m": (
            float(info["origin"]["position"]["x"]),
            float(info["origin"]["position"]["y"]),
        ),
    }
