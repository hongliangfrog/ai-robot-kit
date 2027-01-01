"""按配置组装整机。

配置示例（configs/robot/sim_arm3.yaml）::

    type: assembly
    arms:
      main: {type: sim_arm, num_joints: 3}
    cameras:
      wrist: {type: sim_camera, width: 64, height: 48}
    base: null

单臂、双臂、移动操作只是配置不同（方案 8.0.11）。
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from emb_core.errors import ConfigError, ValidationError
from emb_core.interfaces import Arm, Base, Camera
from emb_core.registry import BuildContext
from emb_core.types import JointCommand, Observation, qualified_joint_names


class RobotAssembly:
    """由若干机械臂、相机和可选底盘组成的整机。"""

    def __init__(
        self,
        arms: Mapping[str, Arm],
        cameras: Mapping[str, Camera] | None = None,
        base: Base | None = None,
        clock_now: Any = None,
        lidar: Any = None,
        battery: Any = None,
        ft_sensors: Mapping[str, Any] | None = None,
        imu: Any = None,
    ) -> None:
        if not arms and base is None:
            raise ConfigError("机器人至少需要一个机械臂或一个底盘")
        self._arms = MappingProxyType(dict(arms))
        self._cameras = MappingProxyType(dict(cameras or {}))
        self._base = base
        self._now = clock_now
        self._lidar = lidar
        self._battery = battery
        self._ft = MappingProxyType(dict(ft_sensors or {}))
        self._imu = imu

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> RobotAssembly:
        reg = ctx.registry
        arms_cfg = cfg.get("arms") or {}
        cams_cfg = cfg.get("cameras") or {}
        if not isinstance(arms_cfg, Mapping) or not isinstance(cams_cfg, Mapping):
            raise ConfigError("robot.arms 与 robot.cameras 必须是字典")
        arms = {
            name: reg.create("arm", {"name": name, **dict(c)}, ctx) for name, c in arms_cfg.items()
        }
        cameras = {
            name: reg.create("camera", {"name": name, **dict(c)}, ctx)
            for name, c in cams_cfg.items()
        }
        base_cfg = cfg.get("base")
        base = reg.create("base", dict(base_cfg), ctx) if base_cfg else None
        lidar_cfg = cfg.get("lidar")
        lidar = (
            reg.create("lidar", {"name": "lidar", **dict(lidar_cfg)}, ctx) if lidar_cfg else None
        )
        bat_cfg = cfg.get("battery")
        if bat_cfg:
            ctx.extras["_base_device"] = base  # 由底盘上报电量的电池适配器需要底盘对象
        battery = reg.create("battery", dict(bat_cfg), ctx) if bat_cfg else None
        ft_cfg = cfg.get("ft_sensors") or {}
        if not isinstance(ft_cfg, Mapping):
            raise ConfigError("robot.ft_sensors 必须是字典（名字 → 传感器配置）")
        ft = {
            name: reg.create("ft_sensor", {"name": name, **dict(c)}, ctx)
            for name, c in ft_cfg.items()
        }
        imu_cfg = cfg.get("imu")
        if imu_cfg:
            ctx.extras["_base_device"] = base  # 仿真 IMU 由底盘真值偏航生成
        imu = reg.create("imu", {"name": "imu", **dict(imu_cfg)}, ctx) if imu_cfg else None
        return cls(
            arms=arms,
            cameras=cameras,
            base=base,
            clock_now=ctx.clock.now_s,
            lidar=lidar,
            battery=battery,
            ft_sensors=ft,
            imu=imu,
        )

    # ---------------------------------------------------------------- 属性

    @property
    def arms(self) -> Mapping[str, Arm]:
        return self._arms

    @property
    def cameras(self) -> Mapping[str, Camera]:
        return self._cameras

    @property
    def base(self) -> Base | None:
        return self._base

    @property
    def lidar(self) -> Any:
        """可选：平面激光雷达（`emb_core.interfaces.Lidar`）。"""
        return self._lidar

    @property
    def battery(self) -> Any:
        """可选：电池（`emb_core.interfaces.Battery`）。"""
        return self._battery

    @property
    def imu(self) -> Any:
        """可选：IMU（`emb_core.interfaces.Imu`）；没有配置时为 None。"""
        return self._imu

    @property
    def ft_sensors(self) -> Mapping[str, Any]:
        """可选：六维力传感器（名字 → `emb_hal.ft_sensor.FtSensorBase`）；没有配置时为空。"""
        return self._ft

    @property
    def action_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for arm_name, arm in self._arms.items():
            names.extend(qualified_joint_names(arm_name, arm.joint_names))
        return tuple(names)

    def replace_base(self, base: Base) -> None:
        """替换底盘对象（组装阶段用于包一层安全过滤 `SafeBase`，未连接时调用）。"""
        if self._base is None:
            raise ConfigError("机器人没有底盘，不能替换")
        self._base = base

    def arm_slices(self) -> dict[str, slice]:
        """每个机械臂在拼接动作向量中的切片。"""
        result: dict[str, slice] = {}
        start = 0
        for arm_name, arm in self._arms.items():
            n = len(arm.joint_names)
            result[arm_name] = slice(start, start + n)
            start += n
        return result

    # ---------------------------------------------------------------- 生命周期

    def _devices(self) -> list[Any]:
        devices: list[Any] = [*self._arms.values(), *self._cameras.values()]
        if self._base is not None:
            devices.append(self._base)
        if self._lidar is not None:
            devices.append(self._lidar)
        devices.extend(self._ft.values())
        if self._imu is not None:
            devices.append(self._imu)
        return devices

    def connect(self) -> None:
        connected: list[Any] = []
        try:
            for device in self._devices():
                device.connect()
                connected.append(device)
        except Exception:
            for device in reversed(connected):
                device.disconnect()
            raise

    def disconnect(self) -> None:
        errors: list[Exception] = []
        for device in reversed(self._devices()):
            try:
                device.disconnect()
            except Exception as exc:  # 断开时尽量全部断开，最后再报错
                errors.append(exc)
        if errors:
            raise errors[0]

    # ---------------------------------------------------------------- 读写

    def read_observation(self) -> Observation:
        joints = {name: arm.read_state() for name, arm in self._arms.items()}
        images = {name: cam.read() for name, cam in self._cameras.items()}
        base_state = self._base.read_state() if self._base is not None else None
        stamps = [s.stamp_s for s in joints.values()]
        if base_state is not None:
            stamps.append(base_state.stamp_s)
        if not stamps and self._now is not None:
            stamps.append(float(self._now()))
        return Observation(
            stamp_s=max(stamps) if stamps else 0.0,
            joints=joints,
            images=images,
            base=base_state,
        )

    def send_arm_command(self, arm: str, cmd: JointCommand) -> None:
        try:
            device = self._arms[arm]
        except KeyError as exc:
            raise ValidationError(f"没有机械臂 {arm!r}，现有 {list(self._arms)}") from exc
        device.send_command(cmd)
