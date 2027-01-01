"""核心数据类型。

约定：
- 所有值对象不可变（`frozen=True`），numpy 数组在构造时复制并设为只读。
- 数值数组统一 `float64`，图像 `uint8`。
- 字段名带单位后缀；时间戳 `stamp_s` 为单调时钟秒。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt

from emb_core.errors import ValidationError

FloatArray = npt.NDArray[np.float64]
# 接口参数：接受序列或数组（实现里统一 np.asarray）
VectorLike = Sequence[float] | npt.NDArray[Any]
MatrixLike = Sequence[Sequence[float]] | npt.NDArray[Any]
UInt8Array = npt.NDArray[np.uint8]


def as_vector(value: Any, name: str, size: int | None = None) -> FloatArray:
    """转换为只读的一维 float64 数组，并检查长度和有限性。"""
    arr = np.array(value, dtype=np.float64, copy=True).reshape(-1)
    if size is not None and arr.shape[0] != size:
        raise ValidationError(f"{name} 长度应为 {size}，实际 {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} 含有 NaN 或 Inf")
    arr.setflags(write=False)
    return arr


def _optional_vector(value: Any, name: str, size: int) -> FloatArray | None:
    return None if value is None else as_vector(value, name, size)


def _check_stamp(stamp_s: float) -> float:
    stamp = float(stamp_s)
    if not math.isfinite(stamp):
        raise ValidationError(f"stamp_s 必须为有限数：{stamp_s}")
    return stamp


def _check_names(names: Sequence[str], size: int, what: str) -> tuple[str, ...]:
    result = tuple(str(n) for n in names)
    if len(result) != size:
        raise ValidationError(f"{what} 名称数量 {len(result)} 与维度 {size} 不一致")
    if len(set(result)) != len(result):
        raise ValidationError(f"{what} 名称重复：{result}")
    return result


@dataclass(frozen=True)
class JointState:
    """关节状态（测量值）。"""

    names: tuple[str, ...]
    position_rad: FloatArray
    velocity_rad_s: FloatArray | None = None
    effort_nm: FloatArray | None = None
    stamp_s: float = 0.0

    def __post_init__(self) -> None:
        pos = as_vector(self.position_rad, "position_rad")
        n = pos.shape[0]
        object.__setattr__(self, "position_rad", pos)
        object.__setattr__(self, "names", _check_names(self.names, n, "关节"))
        object.__setattr__(
            self, "velocity_rad_s", _optional_vector(self.velocity_rad_s, "velocity_rad_s", n)
        )
        object.__setattr__(self, "effort_nm", _optional_vector(self.effort_nm, "effort_nm", n))
        object.__setattr__(self, "stamp_s", _check_stamp(self.stamp_s))

    @property
    def num_joints(self) -> int:
        return int(self.position_rad.shape[0])


@dataclass(frozen=True)
class JointCommand:
    """关节位置指令。

    `velocity_rad_s` 为可选的前馈速度。`hold` 为 True 表示"保持当前位置"，
    由安全链在急停时生成，设备实现应以最稳妥的方式执行（通常是把目标设为当前位置）。
    """

    position_rad: FloatArray
    velocity_rad_s: FloatArray | None = None
    stamp_s: float = 0.0
    hold: bool = False

    def __post_init__(self) -> None:
        pos = as_vector(self.position_rad, "position_rad")
        object.__setattr__(self, "position_rad", pos)
        object.__setattr__(
            self,
            "velocity_rad_s",
            _optional_vector(self.velocity_rad_s, "velocity_rad_s", pos.shape[0]),
        )
        object.__setattr__(self, "stamp_s", _check_stamp(self.stamp_s))

    @property
    def num_joints(self) -> int:
        return int(self.position_rad.shape[0])


@dataclass(frozen=True)
class CameraIntrinsics:
    """针孔相机内参（像素）。畸变系数按 OpenCV 顺序 k1 k2 p1 p2 k3。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValidationError(f"图像尺寸必须为正：{self.width}x{self.height}")
        if self.fx <= 0 or self.fy <= 0:
            raise ValidationError(f"焦距必须为正：fx={self.fx} fy={self.fy}")

    def matrix(self) -> FloatArray:
        """3x3 内参矩阵 K。"""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )


@dataclass(frozen=True)
class CameraFrame:
    """一帧相机数据。

    - `color`：(H, W, 3) uint8，RGB 顺序。
    - `depth_m`：可选，(H, W) float32，单位米，无效值为 0。
    """

    color: UInt8Array
    stamp_s: float
    frame_id: str = "camera"
    depth_m: npt.NDArray[np.float32] | None = None
    intrinsics: CameraIntrinsics | None = None

    def __post_init__(self) -> None:
        color = np.array(self.color, dtype=np.uint8, copy=True)
        if color.ndim != 3 or color.shape[2] != 3:
            raise ValidationError(f"color 形状应为 (H, W, 3)，实际 {color.shape}")
        color.setflags(write=False)
        object.__setattr__(self, "color", color)
        if self.depth_m is not None:
            depth = np.array(self.depth_m, dtype=np.float32, copy=True)
            if depth.shape != color.shape[:2]:
                raise ValidationError(f"depth 形状 {depth.shape} 与 color {color.shape[:2]} 不一致")
            depth.setflags(write=False)
            object.__setattr__(self, "depth_m", depth)
        object.__setattr__(self, "stamp_s", _check_stamp(self.stamp_s))

    @property
    def height(self) -> int:
        return int(self.color.shape[0])

    @property
    def width(self) -> int:
        return int(self.color.shape[1])


@dataclass(frozen=True)
class ImuSample:
    """IMU 采样：加速度（含重力）与角速度，IMU 坐标系。"""

    linear_acceleration_m_s2: FloatArray
    angular_velocity_rad_s: FloatArray
    stamp_s: float
    frame_id: str = "imu"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "linear_acceleration_m_s2",
            as_vector(self.linear_acceleration_m_s2, "linear_acceleration_m_s2", 3),
        )
        object.__setattr__(
            self,
            "angular_velocity_rad_s",
            as_vector(self.angular_velocity_rad_s, "angular_velocity_rad_s", 3),
        )
        object.__setattr__(self, "stamp_s", _check_stamp(self.stamp_s))


@dataclass(frozen=True)
class Pose2D:
    """平面位姿（底盘），`yaw_rad` 归一化到 [-pi, pi)。"""

    x_m: float
    y_m: float
    yaw_rad: float

    def __post_init__(self) -> None:
        for name in ("x_m", "y_m", "yaw_rad"):
            if not math.isfinite(getattr(self, name)):
                raise ValidationError(f"{name} 必须为有限数")
        object.__setattr__(self, "yaw_rad", wrap_angle_rad(self.yaw_rad))

    def compose(self, other: Pose2D) -> Pose2D:
        """self ⊕ other：把 other（在 self 坐标系中表示）变换到 self 的父坐标系。"""
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        return Pose2D(
            self.x_m + c * other.x_m - s * other.y_m,
            self.y_m + s * other.x_m + c * other.y_m,
            self.yaw_rad + other.yaw_rad,
        )

    def inverse(self) -> Pose2D:
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        return Pose2D(-c * self.x_m - s * self.y_m, s * self.x_m - c * self.y_m, -self.yaw_rad)


def wrap_angle_rad(angle_rad: float) -> float:
    """把角度归一化到 [-pi, pi)。"""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class BaseVelocity:
    """底盘速度指令（底盘坐标系）。差速底盘忽略 `vy_m_s`。"""

    vx_m_s: float = 0.0
    vy_m_s: float = 0.0
    wz_rad_s: float = 0.0
    stamp_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("vx_m_s", "vy_m_s", "wz_rad_s", "stamp_s"):
            if not math.isfinite(getattr(self, name)):
                raise ValidationError(f"{name} 必须为有限数")


@dataclass(frozen=True)
class BaseState:
    """底盘状态：里程计位姿（odom 坐标系）与当前速度。"""

    pose: Pose2D
    velocity: BaseVelocity
    stamp_s: float


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class Observation:
    """一次观测：各部件状态 + 各相机图像 + 任务附加特征。

    - `joints`：键为机械臂名（如 "main"、"left"）。
    - `images`：键为相机名（如 "wrist"、"head"）。
    - `features`：任务相关的附加向量（如目标位置），键为特征名。
    - `base`：底盘状态，可选。
    """

    stamp_s: float
    joints: Mapping[str, JointState] = field(default_factory=dict)
    images: Mapping[str, CameraFrame] = field(default_factory=dict)
    features: Mapping[str, FloatArray] = field(default_factory=dict)
    base: BaseState | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "stamp_s", _check_stamp(self.stamp_s))
        object.__setattr__(self, "joints", _freeze_mapping(self.joints))
        object.__setattr__(self, "images", _freeze_mapping(self.images))
        object.__setattr__(
            self,
            "features",
            _freeze_mapping({k: as_vector(v, f"features[{k}]") for k, v in self.features.items()}),
        )

    def with_features(self, **features: Any) -> Observation:
        """返回增加（或覆盖）了附加特征的新观测。"""
        merged: dict[str, Any] = dict(self.features)
        merged.update(features)
        return Observation(
            stamp_s=self.stamp_s,
            joints=self.joints,
            images=self.images,
            features=merged,
            base=self.base,
        )

    def joint(self, arm: str = "main") -> JointState:
        try:
            return self.joints[arm]
        except KeyError as exc:
            raise ValidationError(f"观测中没有机械臂 {arm!r}，现有 {list(self.joints)}") from exc


@dataclass(frozen=True)
class ActionChunk:
    """动作块：从 `stamp_s` 开始、间隔 `dt_s` 的一段目标关节位置。

    - `positions_rad`：(T, D)，D 为所有受控关节拼接后的维度。
    - `names`：长度 D 的关节名，按机械臂顺序拼接，形如 "main/shoulder"。
    """

    stamp_s: float
    dt_s: float
    positions_rad: FloatArray
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        arr = np.array(self.positions_rad, dtype=np.float64, copy=True)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValidationError(f"positions_rad 形状应为 (T, D) 且 T>=1，实际 {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValidationError("positions_rad 含有 NaN 或 Inf")
        if not (self.dt_s > 0 and math.isfinite(self.dt_s)):
            raise ValidationError(f"dt_s 必须为正数：{self.dt_s}")
        arr.setflags(write=False)
        object.__setattr__(self, "positions_rad", arr)
        object.__setattr__(self, "names", _check_names(self.names, arr.shape[1], "动作"))
        object.__setattr__(self, "stamp_s", _check_stamp(self.stamp_s))

    @property
    def horizon(self) -> int:
        return int(self.positions_rad.shape[0])

    @property
    def dim(self) -> int:
        return int(self.positions_rad.shape[1])

    @property
    def end_s(self) -> float:
        """最后一个动作的时刻。"""
        return self.stamp_s + (self.horizon - 1) * self.dt_s


def qualified_joint_names(arm: str, names: Sequence[str]) -> tuple[str, ...]:
    """把关节名加上机械臂前缀：("main", ["a","b"]) -> ("main/a", "main/b")。"""
    return tuple(f"{arm}/{n}" for n in names)
