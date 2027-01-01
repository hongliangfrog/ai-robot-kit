"""注册 emb_hal 的组件。重依赖实现用延迟注册，未选中时不导入。"""

from __future__ import annotations

from emb_core.registry import Registry
from emb_hal.kinematic_scene import KinematicSceneArm
from emb_hal.robot import RobotAssembly
from emb_hal.sim_arm import SimArm
from emb_hal.sim_base import SimBase
from emb_hal.sim_camera import SimCamera


def register(registry: Registry) -> None:
    registry.add("robot", "assembly", RobotAssembly)
    registry.add("arm", "sim_arm", SimArm)
    registry.add("camera", "sim_camera", SimCamera)
    registry.add("base", "sim_base", SimBase)

    registry.add("arm", "kinematic_scene_arm", KinematicSceneArm)
    registry.add_lazy("arm", "so101", "emb_hal.so101:SO101Arm")
    registry.add_lazy("arm", "mujoco", "emb_hal.mujoco:MujocoArm")
    registry.add_lazy("camera", "mujoco", "emb_hal.mujoco:MujocoCamera")
    registry.add_lazy("base", "mujoco", "emb_hal.mujoco:MujocoBase")
    registry.add_lazy("lidar", "mujoco", "emb_hal.mujoco:MujocoLidar")
    registry.add_lazy("battery", "mujoco", "emb_hal.mujoco:MujocoBatteryDevice")
    # 真机设备（ADR-0022）：串口 / 驱动库在 connect() 时才打开
    registry.add_lazy("base", "serial_diff", "emb_hal.real_base:SerialBase")
    registry.add_lazy("lidar", "rplidar", "emb_hal.real_lidar:RPLidar")
    registry.add_lazy("camera", "realsense", "emb_hal.realsense_camera:RealSenseCamera")
    registry.add_lazy("battery", "base_reported", "emb_hal.real_base:BaseReportedBattery")
    registry.add_lazy("camera", "opencv", "emb_hal.opencv_camera:OpenCVCamera")
    # 无硬件干跑（ADR-0029）：真实驱动 + 假传输层
    registry.add_lazy("base", "fake_serial_base", "emb_hal.fakes:fake_serial_base")
    registry.add_lazy("lidar", "fake_rplidar", "emb_hal.fakes:fake_rplidar")
    registry.add_lazy("arm", "fake_so101", "emb_hal.fakes:fake_so101")
    registry.add_lazy("camera", "fake_rgbd", "emb_hal.fakes:FakeRgbdCamera")
    # 集成待办 P2-1：CANopen（CiA 402）底盘、六维力传感器；只改 robot/*.yaml 即可切换
    registry.add_lazy("base", "canopen", "emb_hal.canopen:CanopenBase")
    registry.add_lazy("ft_sensor", "sim", "emb_hal.ft_sensor:SimFtSensor")
    registry.add_lazy(
        "imu", "sim", "emb_hal.imu:SimImu"
    )  # 第三轮 v1；真机厂商驱动实现 Imu 协议后在此注册
