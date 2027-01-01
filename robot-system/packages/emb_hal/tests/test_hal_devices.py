from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.clock import SimClock
from emb_core.errors import ConfigError, ValidationError
from emb_core.interfaces import Arm, Base, Camera, Robot
from emb_core.registry import BuildContext, Registry
from emb_core.testing.contracts import ArmContract, BaseContract, CameraContract
from emb_core.types import BaseVelocity, JointCommand
from emb_hal import RobotAssembly, SimArm, SimBase, SimCamera
from emb_hal.plugins import register


class TestSimArmContract(ArmContract, unittest.TestCase):
    def make_arm(self) -> Arm:
        return SimArm(name="main", num_joints=3, clock=SimClock())


class TestSimCameraContract(CameraContract, unittest.TestCase):
    def make_camera(self) -> Camera:
        return SimCamera(name="wrist", clock=SimClock(), with_depth=True)


class TestSimBaseContract(BaseContract, unittest.TestCase):
    def make_base(self) -> Base:
        return SimBase(clock=SimClock())


class TestSimArmDynamics(unittest.TestCase):
    def test_tracks_target(self) -> None:
        clock = SimClock()
        arm = SimArm(num_joints=2, clock=clock, max_velocity_rad_s=10.0, time_constant_s=0.05)
        arm.connect()
        arm.send_command(JointCommand(position_rad=[0.5, -0.5]))
        clock.advance_s(1.0)
        np.testing.assert_allclose(arm.read_state().position_rad, [0.5, -0.5], atol=1e-6)

    def test_velocity_limited(self) -> None:
        clock = SimClock()
        arm = SimArm(num_joints=1, clock=clock, max_velocity_rad_s=0.5, time_constant_s=0.01)
        arm.connect()
        arm.send_command(JointCommand(position_rad=[2.0]))
        clock.advance_s(1.0)
        self.assertAlmostEqual(float(arm.read_state().position_rad[0]), 0.5, places=3)

    def test_hard_limits_clip(self) -> None:
        clock = SimClock()
        arm = SimArm(num_joints=1, clock=clock, upper_rad=[1.0], max_velocity_rad_s=100.0)
        arm.connect()
        arm.send_command(JointCommand(position_rad=[3.0]))
        clock.advance_s(2.0)
        self.assertLessEqual(float(arm.read_state().position_rad[0]), 1.0)

    def test_hold_keeps_position(self) -> None:
        clock = SimClock()
        arm = SimArm(num_joints=1, clock=clock, max_velocity_rad_s=1.0)
        arm.connect()
        arm.send_command(JointCommand(position_rad=[1.0]))
        clock.advance_s(0.3)
        q_before = float(arm.read_state().position_rad[0])
        arm.send_command(JointCommand(position_rad=[1.0], hold=True))
        clock.advance_s(1.0)
        self.assertAlmostEqual(float(arm.read_state().position_rad[0]), q_before, places=6)


class TestSimBase(unittest.TestCase):
    def test_integrates_and_times_out(self) -> None:
        clock = SimClock()
        base = SimBase(clock=clock, max_linear_accel_m_s2=100.0, command_timeout_s=0.5)
        base.connect()
        base.send_velocity(BaseVelocity(vx_m_s=0.2))
        clock.advance_s(0.4)
        x_mid = base.read_state().pose.x_m
        self.assertAlmostEqual(x_mid, 0.08, places=2)
        clock.advance_s(2.0)
        state = base.read_state()
        self.assertAlmostEqual(state.velocity.vx_m_s, 0.0)
        self.assertLess(state.pose.x_m, 0.2 * 0.6)

    def test_speed_clamped_and_nonholonomic(self) -> None:
        clock = SimClock()
        base = SimBase(
            clock=clock, holonomic=False, max_linear_m_s=0.3, max_linear_accel_m_s2=100.0
        )
        base.connect()
        base.send_velocity(BaseVelocity(vx_m_s=1.0, vy_m_s=1.0))
        clock.advance_s(0.2)
        v = base.read_state().velocity
        self.assertAlmostEqual(v.vy_m_s, 0.0)
        self.assertAlmostEqual(v.vx_m_s, 0.3, places=6)

    def test_turning(self) -> None:
        clock = SimClock()
        base = SimBase(clock=clock, max_angular_accel_rad_s2=100.0, command_timeout_s=5.0)
        base.connect()
        base.send_velocity(BaseVelocity(wz_rad_s=0.5))
        clock.advance_s(1.0)
        self.assertAlmostEqual(base.read_state().pose.yaw_rad, 0.5, places=2)


class TestRobotAssembly(unittest.TestCase):
    def build(self) -> RobotAssembly:
        reg = Registry()
        register(reg)
        ctx = BuildContext(registry=reg, clock=SimClock())
        robot = reg.create(
            "robot",
            {
                "type": "assembly",
                "arms": {
                    "left": {"type": "sim_arm", "num_joints": 2},
                    "right": {"type": "sim_arm", "num_joints": 3},
                },
                "cameras": {"head": {"type": "sim_camera"}},
                "base": {"type": "sim_base"},
            },
            ctx,
        )
        self.assertIsInstance(robot, RobotAssembly)
        return robot  # type: ignore[no-any-return]

    def test_protocol_and_names(self) -> None:
        robot = self.build()
        self.assertIsInstance(robot, Robot)
        self.assertEqual(
            robot.action_names, ("left/j1", "left/j2", "right/j1", "right/j2", "right/j3")
        )
        self.assertEqual(robot.arm_slices()["right"], slice(2, 5))

    def test_observation(self) -> None:
        robot = self.build()
        robot.connect()
        obs = robot.read_observation()
        self.assertEqual(set(obs.joints), {"left", "right"})
        self.assertEqual(set(obs.images), {"head"})
        self.assertIsNotNone(obs.base)
        robot.send_arm_command("left", JointCommand(position_rad=[0.1, 0.2]))
        with self.assertRaises(ValidationError):
            robot.send_arm_command("nope", JointCommand(position_rad=[0.1]))
        robot.disconnect()

    def test_empty_robot_rejected(self) -> None:
        with self.assertRaises(ConfigError):
            RobotAssembly(arms={})


class TestLazyAdapters(unittest.TestCase):
    def test_so101_requires_calibration(self) -> None:
        from emb_hal.so101 import SO101Arm

        with self.assertRaises(ConfigError):
            SO101Arm(port="/dev/null", lower_rad=[None] * 6, upper_rad=[0.0] * 6)
        with self.assertRaises(ConfigError):
            SO101Arm(port=None, lower_rad=[0.0] * 6, upper_rad=[1.0] * 6)

    def test_so101_unit_conversion(self) -> None:
        from emb_hal.so101 import SO101Arm

        arm = SO101Arm(port="/dev/null", lower_rad=[-3.0] * 6, upper_rad=[3.0] * 6)
        raw = np.array([90.0, -45.0, 0.0, 10.0, 0.0, 50.0])
        rad = arm._to_rad(raw.copy())
        self.assertAlmostEqual(rad[0], math.pi / 2)
        self.assertAlmostEqual(rad[5], 0.75)
        np.testing.assert_allclose(arm._from_rad(rad), raw)


if __name__ == "__main__":
    unittest.main()
