"""emb_hal：L1 硬件抽象层。

仿真实现（无重依赖）：`SimArm`、`SimCamera`、`SimBase`、`RobotAssembly`。
真机 / 物理仿真适配器（按需安装 extra）：`emb_hal.so101`、`emb_hal.opencv_camera`、`emb_hal.mujoco`。
"""

from __future__ import annotations

from emb_hal.robot import RobotAssembly
from emb_hal.sim_arm import SimArm
from emb_hal.sim_base import SimBase
from emb_hal.sim_camera import SimCamera

__all__ = ["RobotAssembly", "SimArm", "SimBase", "SimCamera"]
