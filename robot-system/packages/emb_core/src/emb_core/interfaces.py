"""组件接口（结构化类型）。

实现不需要继承这些类，只要方法签名一致即可（`typing.Protocol`）。
每个接口在 `emb_core.testing.contracts` 中有对应的契约测试，所有实现必须通过。
"""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from emb_core.types import (
    ActionChunk,
    BaseState,
    BaseVelocity,
    CameraFrame,
    FloatArray,
    ImuSample,
    JointCommand,
    JointState,
    Observation,
)

# ------------------------------------------------------------------ 硬件抽象层（L1）


@runtime_checkable
class Device(Protocol):
    """所有设备共有的生命周期。"""

    name: str

    def connect(self) -> None:
        """建立连接。重复调用应无副作用。"""
        ...

    def disconnect(self) -> None:
        """断开连接。未连接时调用应无副作用。"""
        ...

    @property
    def is_connected(self) -> bool: ...


@runtime_checkable
class Arm(Device, Protocol):
    """机械臂。仿真和真机实现同一接口。

    调用方必须保证 `send_command` 的指令已经过安全链；设备实现仍应做最后一道硬限位裁剪。
    """

    @property
    def joint_names(self) -> tuple[str, ...]: ...

    def read_state(self) -> JointState:
        """读取关节状态。未连接时抛 `DeviceNotConnectedError`。"""
        ...

    def send_command(self, cmd: JointCommand) -> None:
        """下发关节位置指令。维度不符抛 `ValidationError`。"""
        ...


@runtime_checkable
class Camera(Device, Protocol):
    """相机。"""

    def read(self) -> CameraFrame:
        """读取最新一帧（RGB，单调时钟时间戳）。"""
        ...


@runtime_checkable
class Imu(Device, Protocol):
    """IMU。"""

    def read(self) -> Sequence[ImuSample]:
        """读取自上次调用以来的全部采样（按时间排序）。"""
        ...


@runtime_checkable
class Base(Device, Protocol):
    """移动底盘。"""

    def read_state(self) -> BaseState:
        """读取里程计位姿与速度。"""
        ...

    def send_velocity(self, cmd: BaseVelocity) -> None:
        """下发速度指令。实现必须在指令超时（见配置）后自动停车。"""
        ...

    def stop(self) -> None:
        """立即停车。"""
        ...


@runtime_checkable
class Lidar(Device, Protocol):
    """平面激光雷达（ADR-0022）。角度在**机体系**（0 = 正前方，逆时针为正，已计入安装偏航），无回波为 inf。"""

    def read(self) -> tuple[FloatArray, FloatArray]:
        """最新一整圈扫描 (angles_rad, ranges_m)。超过 `stale_timeout_s` 没有新数据抛 `HardwareError`。"""
        ...


@runtime_checkable
class Battery(Protocol):
    """电池 / BMS（ADR-0022）。"""

    def voltage(self) -> float: ...

    def soc(self) -> float:
        """剩余电量 [0, 1]。"""
        ...

    @property
    def charging(self) -> bool: ...


@runtime_checkable
class Robot(Protocol):
    """整机：按配置组合的机械臂、相机、底盘。单臂、双臂、移动操作只是配置不同。"""

    @property
    def arms(self) -> Mapping[str, Arm]: ...

    @property
    def cameras(self) -> Mapping[str, Camera]: ...

    @property
    def base(self) -> Base | None: ...

    @property
    def action_names(self) -> tuple[str, ...]:
        """全部受控关节名（"<臂>/<关节>"），按臂的配置顺序拼接。"""
        ...

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def read_observation(self) -> Observation:
        """读取全部设备，组成一次观测。"""
        ...

    def send_arm_command(self, arm: str, cmd: JointCommand) -> None:
        """向指定机械臂下发指令（调用方负责先过安全链）。"""
        ...


# ------------------------------------------------------------------ 策略（L2）


@dataclass(frozen=True)
class PolicySpec:
    """策略的输入输出规格。

    - `action_names`：动作维度名（如 "main/j1"），顺序与 `ActionChunk.names` 一致。
    - `image_keys`：需要的相机名。
    - `feature_keys`：需要的附加特征名（如 "goal_xyz_m"）。
    - `horizon`：每次输出的动作步数；`dt_s`：动作间隔。
    """

    action_names: tuple[str, ...]
    image_keys: tuple[str, ...] = ()
    feature_keys: tuple[str, ...] = ()
    horizon: int = 1
    dt_s: float = 0.1


@runtime_checkable
class Policy(Protocol):
    """策略：观测 → 动作块。"""

    @property
    def spec(self) -> PolicySpec: ...

    def reset(self) -> None:
        """新 episode 开始时调用，清除内部状态。"""
        ...

    def act(self, obs: Observation) -> ActionChunk:
        """根据观测输出动作块，`ActionChunk.stamp_s` 应等于 `obs.stamp_s`。"""
        ...


# ------------------------------------------------------------------ 安全（L2）


class SafetyLevel(enum.IntEnum):
    """安全判定结果，数值越大越严重。"""

    OK = 0
    CLAMPED = 1
    ESTOP = 2


@dataclass(frozen=True)
class SafetyDecision:
    """一个过滤器的判定。`command` 为过滤后的指令；ESTOP 时为保持指令。"""

    level: SafetyLevel
    command: JointCommand
    reasons: tuple[str, ...] = ()


@runtime_checkable
class SafetyFilter(Protocol):
    """安全过滤器：给定当前状态，检查并修正指令。必须是无副作用的纯函数。"""

    name: str

    def filter(self, cmd: JointCommand, state: JointState) -> SafetyDecision: ...


# ------------------------------------------------------------------ 技能（L3）与任务（L4）


class SkillStatus(enum.Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ABORTED = "aborted"  # 安全停止或外部中止


@dataclass(frozen=True)
class SkillResult:
    status: SkillStatus
    reason: str = ""
    duration_s: float = 0.0
    info: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is SkillStatus.SUCCEEDED


@runtime_checkable
class Skill(Protocol):
    """技能：给定参数执行一段有明确成功 / 失败判据的行为。"""

    name: str

    def execute(self, args: Mapping[str, Any]) -> SkillResult: ...


@dataclass(frozen=True)
class PlanStep:
    """计划中的一步：技能名 + 参数。"""

    skill: str
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    instruction: str
    steps: tuple[PlanStep, ...]


@runtime_checkable
class Planner(Protocol):
    """规划器：自然语言指令 → 结构化计划。"""

    def plan(self, instruction: str, context: Mapping[str, Any]) -> Plan: ...


# ------------------------------------------------------------------ 空间感知（L2）


class TrackingState(enum.Enum):
    TRACKING = "tracking"
    LOST = "lost"
    INITIALIZING = "initializing"


@dataclass(frozen=True)
class PoseEstimate:
    """定位结果。`T_map_body` 为 4x4 齐次矩阵；`covariance` 为可选 6x6（平移在前）。"""

    stamp_s: float
    T_map_body: FloatArray
    state: TrackingState
    covariance: FloatArray | None = None


@runtime_checkable
class Localizer(Protocol):
    """定位器（SLAM / VIO 后端的适配器）。"""

    def latest(self) -> PoseEstimate | None:
        """最新定位结果，没有时返回 None。"""
        ...

    def relocalize(self) -> bool:
        """请求重定位，返回是否成功发起。"""
        ...


@dataclass(frozen=True)
class Detection:
    """二维检测结果（像素坐标）。`mask` 可选：实例分割掩码 (H, W) bool（分割模型 / 仿真分割图提供）。"""

    label: str
    score: float
    box_xyxy: tuple[float, float, float, float]
    mask: Any = field(default=None, compare=False, repr=False)


@runtime_checkable
class Detector(Protocol):
    def detect(self, frame: CameraFrame) -> Sequence[Detection]: ...


@dataclass(frozen=True)
class ObjectInstance:
    """语义地图中的物体实例（地图坐标系）。"""

    object_id: int
    label: str
    position_m: FloatArray
    confidence: float
    first_seen_s: float
    last_seen_s: float
    observations: int


@runtime_checkable
class Mapper(Protocol):
    """建图后端（RTAB-Map 等）的适配器接口（方案 8.0.4）。

    地图文件格式由后端决定，本接口只管理生命周期；定位通过 `Localizer` 获取。
    """

    def start_mapping(self) -> None:
        """开始（或继续）建图。"""
        ...

    def stop_mapping(self) -> None:
        """停止建图，进入纯定位模式。"""
        ...

    def save_map(self, path: str) -> None: ...

    def load_map(self, path: str) -> None:
        """加载地图并进入纯定位模式；之后需要 `Localizer.relocalize()`。"""
        ...

    @property
    def is_mapping(self) -> bool: ...


@runtime_checkable
class SimScene(Protocol):
    """仿真场景的特权接口（ADR-0016）。

    物体真值只给任务判定、脚本专家和数据生成使用，**不进入策略的 `Observation`**。
    由 `emb_apps.build` 通过 `BuildContext.extras["scene"]` 传递；真机没有这个对象。
    """

    @property
    def object_names(self) -> tuple[str, ...]: ...

    def object_pose(self, name: str) -> FloatArray:
        """物体在世界坐标系中的 4x4 位姿。"""
        ...

    def set_object_pose(self, name: str, T_world_obj: FloatArray) -> None:
        """设置物体位姿并清零速度（episode 复位用）。"""
        ...

    def reset(self, seed: int | None = None) -> None:
        """恢复初始状态；给定种子时按场景配置做域随机化。"""
        ...

    def T_world_base(self, arm: str) -> FloatArray:
        """机械臂基座在世界坐标系中的位姿。"""
        ...


@runtime_checkable
class SemanticMap(Protocol):
    """物体级语义地图。"""

    def observe(self, label: str, position_m: FloatArray, stamp_s: float, score: float) -> int:
        """融合一次观测，返回关联到的物体 id。"""
        ...

    def query(self, label: str | None = None) -> Sequence[ObjectInstance]:
        """按类别查询物体（None 表示全部），按置信度降序。"""
        ...

    def mark_missing(self, object_id: int, stamp_s: float) -> None:
        """在应该能看到该物体的位置没有看到时调用，降低其置信度。"""
        ...
