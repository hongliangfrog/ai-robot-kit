"""MuJoCo 移动底盘、激光、电池、行人（小模型，未安装 MuJoCo 时跳过）。"""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None

XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <geom name="wall" type="box" pos="2 0 0.5" size="0.05 2 0.5"/>
    <body name="chassis">
      <joint name="base_x" type="slide" axis="1 0 0" damping="5" armature="1"/>
      <joint name="base_y" type="slide" axis="0 1 0" damping="5" armature="1"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" damping="2" armature="0.5"/>
      <geom type="cylinder" size="0.25 0.15" pos="0 0 0.17" mass="25" contype="2" conaffinity="1"/>
    </body>
    <body name="person" mocap="true" pos="0 3 0">
      <geom type="capsule" size="0.2 0.65" pos="0 0 0.85"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="base_x" joint="base_x" kv="800" forcerange="-400 400" ctrlrange="-1 1"/>
    <velocity name="base_y" joint="base_y" kv="800" forcerange="-400 400" ctrlrange="-1 1"/>
    <velocity name="base_yaw" joint="base_yaw" kv="120" forcerange="-150 150" ctrlrange="-2 2"/>
  </actuator>
</mujoco>
"""


@unittest.skipUnless(HAS_MUJOCO, "未安装 mujoco")
class MobileHalTest(unittest.TestCase):
    def setUp(self) -> None:
        from emb_core.clock import SimClock
        from emb_hal.mujoco import MujocoBase, MujocoLidar, SimCache

        self.tmp = tempfile.TemporaryDirectory()
        self.xml = Path(self.tmp.name) / "m.xml"
        self.xml.write_text(XML, encoding="utf-8")
        self.clock = SimClock()
        cache = SimCache({}, {})
        self.base = MujocoBase(
            str(self.xml), clock=self.clock, max_linear_m_s=0.5, command_timeout_s=0.3
        )
        self.base._cache = cache
        self.base.connect()
        self.lidar = MujocoLidar(
            str(self.xml), body="chassis", num_beams=72, fov_deg=360, clock=self.clock
        )
        self.lidar._cache = cache
        self.lidar.connect()
        self.sim = self.base._sim

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_body_frame_velocity_and_timeout(self) -> None:
        from emb_core.types import BaseVelocity, Pose2D

        self.base.reset_pose(Pose2D(0.0, 0.0, math.pi / 2))
        self.base.send_velocity(BaseVelocity(0.3, 0.0, 0.0, 0.0))  # 机体前进 = 世界 +Y
        self.clock.advance_s(0.25)
        s = self.base.read_state()
        self.assertGreater(s.pose.y_m, 0.03)
        self.assertLess(abs(s.pose.x_m), 0.005)
        self.assertAlmostEqual(s.velocity.vx_m_s, 0.3, delta=0.05)
        self.clock.advance_s(1.0)  # 超时自动停车
        self.assertLess(abs(self.base.read_state().velocity.vx_m_s), 0.02)

    def test_speed_limit_and_odom_noise(self) -> None:
        from emb_core.types import BaseVelocity

        self.base.send_velocity(BaseVelocity(2.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(self.base._cmd.vx_m_s, 0.5)
        self.base._odom_noise = 0.05
        for _ in range(8):
            self.base.send_velocity(BaseVelocity(0.4, 0.0, 0.0, self.clock.now_s()))
            self.clock.advance_s(0.1)
            self.base.read_state()
        odom, true = self.base.read_state().pose, self.base.true_pose()
        self.assertGreater(math.hypot(odom.x_m - true.x_m, odom.y_m - true.y_m), 1e-4)

    def test_lidar_range_to_wall(self) -> None:
        angles, ranges = self.lidar.read()
        front = ranges[int(np.argmin(np.abs(angles)))]
        self.assertAlmostEqual(float(front), 1.95, delta=0.02)  # 墙面 x = 1.95
        back = ranges[int(np.argmin(np.abs(np.abs(angles) - math.pi)))]
        self.assertTrue(np.isinf(back))  # 后方没有东西（地面不在扫描平面）

    def test_battery_drain_and_charge(self) -> None:
        from emb_core.types import BaseVelocity, Pose2D
        from emb_hal.mujoco import SimBattery

        bat = SimBattery(
            self.sim,
            self.base,
            capacity_wh=0.01,
            idle_w=10.0,
            charge_w=100.0,
            dock_xy_m=[1.0, 0.0],
            dock_radius_m=0.05,
            soc0=1.0,
        )
        self.clock.advance_s(1.0)
        self.base.read_state()
        drained = bat.soc()
        self.assertAlmostEqual(drained, 1.0 - 10.0 / 36.0, delta=0.01)
        self.assertLess(bat.voltage(), bat.v_full)
        self.base.reset_pose(Pose2D(1.0, 0.0, 0.0))
        self.assertTrue(bat.charging)
        self.clock.advance_s(0.5)
        self.base.read_state()
        self.assertGreater(bat.soc(), drained)
        self.base.send_velocity(BaseVelocity(0.0, 0.0, 0.0, 0.0))

    def test_pedestrian_walks_and_yields(self) -> None:
        from emb_hal.mujoco import PedestrianDriver

        ped = PedestrianDriver(self.sim, "person")
        ped.walk([(0.0, 3.0), (0.0, 1.0)], speed_m_s=1.0, loop=False)
        self.clock.advance_s(1.0)
        self.base.read_state()
        self.assertAlmostEqual(float(ped.position()[1]), 2.0, delta=0.02)
        # 礼让：机器人（原点）在前方 0.7 m 内、挡在行进线上时停步
        ped.watch(lambda: np.zeros(2), stop_distance_m=0.7)
        self.clock.advance_s(2.0)
        self.base.read_state()
        stopped = float(ped.position()[1])
        self.assertGreater(stopped, 0.3)
        self.assertLess(stopped, 1.05)
        ped.park()
        np.testing.assert_allclose(ped.position(), [0.0, 3.0])


if __name__ == "__main__":
    unittest.main()
