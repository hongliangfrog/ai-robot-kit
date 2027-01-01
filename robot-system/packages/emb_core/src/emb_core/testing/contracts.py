"""接口契约测试套件（mixin）。

用法::

    class TestSimArmContract(ArmContract, unittest.TestCase):
        def make_arm(self) -> Arm:
            return SimArm(name="main", num_joints=3)

契约只检查所有实现都必须满足的行为，不检查实现细节。
"""

from __future__ import annotations

import unittest
from typing import Any

import numpy as np

from emb_core.errors import DeviceNotConnectedError, ValidationError
from emb_core.interfaces import (
    Arm,
    Base,
    Camera,
    Localizer,
    Policy,
    SafetyFilter,
    SafetyLevel,
    SemanticMap,
    TrackingState,
)
from emb_core.types import BaseVelocity, JointCommand, JointState, Observation


def _as_case(obj: Any) -> unittest.TestCase:
    """mixin 最终会和 `unittest.TestCase` 组合；这里只为类型检查做转换。"""
    return obj  # type: ignore[no-any-return]


class ArmContract:
    """`Arm` 契约。"""

    def make_arm(self) -> Arm:
        raise NotImplementedError

    def test_arm_protocol(self) -> None:
        tc = _as_case(self)
        tc.assertIsInstance(self.make_arm(), Arm)

    def test_arm_requires_connect(self) -> None:
        tc = _as_case(self)
        arm = self.make_arm()
        tc.assertFalse(arm.is_connected)
        with tc.assertRaises(DeviceNotConnectedError):
            arm.read_state()

    def test_arm_connect_idempotent(self) -> None:
        tc = _as_case(self)
        arm = self.make_arm()
        arm.connect()
        arm.connect()
        tc.assertTrue(arm.is_connected)
        arm.disconnect()
        arm.disconnect()
        tc.assertFalse(arm.is_connected)

    def test_arm_state_shape_and_names(self) -> None:
        tc = _as_case(self)
        arm = self.make_arm()
        arm.connect()
        try:
            state = arm.read_state()
            tc.assertIsInstance(state, JointState)
            tc.assertEqual(state.names, arm.joint_names)
            tc.assertEqual(state.position_rad.shape, (len(arm.joint_names),))
        finally:
            arm.disconnect()

    def test_arm_timestamps_monotonic(self) -> None:
        tc = _as_case(self)
        arm = self.make_arm()
        arm.connect()
        try:
            stamps = [arm.read_state().stamp_s for _ in range(5)]
            tc.assertEqual(stamps, sorted(stamps))
        finally:
            arm.disconnect()

    def test_arm_rejects_wrong_dimension(self) -> None:
        tc = _as_case(self)
        arm = self.make_arm()
        arm.connect()
        try:
            n = len(arm.joint_names)
            with tc.assertRaises(ValidationError):
                arm.send_command(JointCommand(position_rad=np.zeros(n + 1)))
        finally:
            arm.disconnect()

    def test_arm_hold_command_accepted(self) -> None:
        arm = self.make_arm()
        arm.connect()
        try:
            state = arm.read_state()
            arm.send_command(JointCommand(position_rad=state.position_rad, hold=True))
        finally:
            arm.disconnect()


class CameraContract:
    """`Camera` 契约。"""

    def make_camera(self) -> Camera:
        raise NotImplementedError

    def test_camera_protocol(self) -> None:
        _as_case(self).assertIsInstance(self.make_camera(), Camera)

    def test_camera_requires_connect(self) -> None:
        tc = _as_case(self)
        cam = self.make_camera()
        with tc.assertRaises(DeviceNotConnectedError):
            cam.read()

    def test_camera_frame_format(self) -> None:
        tc = _as_case(self)
        cam = self.make_camera()
        cam.connect()
        try:
            frame = cam.read()
            tc.assertEqual(frame.color.dtype, np.uint8)
            tc.assertEqual(frame.color.ndim, 3)
            tc.assertEqual(frame.color.shape[2], 3)
            second = cam.read()
            tc.assertGreaterEqual(second.stamp_s, frame.stamp_s)
        finally:
            cam.disconnect()


class BaseContract:
    """`Base` 契约。"""

    def make_base(self) -> Base:
        raise NotImplementedError

    def test_base_protocol(self) -> None:
        _as_case(self).assertIsInstance(self.make_base(), Base)

    def test_base_requires_connect(self) -> None:
        tc = _as_case(self)
        base = self.make_base()
        with tc.assertRaises(DeviceNotConnectedError):
            base.read_state()

    def test_base_stop_zeroes_velocity(self) -> None:
        tc = _as_case(self)
        base = self.make_base()
        base.connect()
        try:
            base.send_velocity(BaseVelocity(vx_m_s=0.1))
            base.stop()
            state = base.read_state()
            tc.assertAlmostEqual(state.velocity.vx_m_s, 0.0)
            tc.assertAlmostEqual(state.velocity.wz_rad_s, 0.0)
        finally:
            base.disconnect()


class RealBaseFailsafeContract:
    """真机底盘的失效语义契约（docs/history/integration-readiness-todo.md P2-2）。

    所有真机 `Base` 驱动（SerialBase、CanopenBase、以后的厂商驱动）跑同一套：
    1. 指令超时自动停车；2. 驱动器数据过期 → `read_state` 抛 `HardwareError`；
    3. 故障锁存，`reset_fault()` 之前一直报错；4. 提供 `disable_torque()`（停止类别 0）。

    子类提供：
    - `make_base()`：未连接的底盘，**时钟可控**（后台看门狗线程关闭，由测试调用 `watchdog()`）；
    - `advance(base, dt_s)`：推进底盘时钟 dt_s 秒；
    - `cut_link(base)`：让驱动器不再回数据（模拟断线）；
    - `inject_fault(base)`：让驱动器报故障；`clear_fault_source(base)`：排除故障源（复位前）；
    - `commanded_speed(base)`：驱动器当前收到的轮速指令绝对值之和（判断是否已停车）。
    """

    cmd_timeout_s: float = 0.3
    stale_timeout_s: float = 0.3

    def make_base(self) -> Any:
        raise NotImplementedError

    def advance(self, base: Any, dt_s: float) -> None:
        raise NotImplementedError

    def cut_link(self, base: Any) -> None:
        raise NotImplementedError

    def inject_fault(self, base: Any) -> None:
        raise NotImplementedError

    def clear_fault_source(self, base: Any) -> None:
        raise NotImplementedError

    def commanded_speed(self, base: Any) -> float:
        raise NotImplementedError

    def test_failsafe_cmd_timeout_stops(self) -> None:
        tc = _as_case(self)
        base = self.make_base()
        base.connect()
        try:
            base.send_velocity(BaseVelocity(vx_m_s=0.2))
            tc.assertGreater(self.commanded_speed(base), 0.0)
            self.advance(base, self.cmd_timeout_s * 0.5)
            tc.assertFalse(base.watchdog())  # 未超时：不动作
            self.advance(base, self.cmd_timeout_s)
            # 超时：必须已停车。有后台线程的驱动（SerialBase）可能已先于这次调用刹停，
            # 因此只断言结果（速度为零），不要求停车由本次 watchdog() 触发
            base.watchdog()
            tc.assertAlmostEqual(self.commanded_speed(base), 0.0)
        finally:
            base.disconnect()

    def test_failsafe_stale_data_raises(self) -> None:
        from emb_core.errors import HardwareError

        tc = _as_case(self)
        base = self.make_base()
        base.connect()
        try:
            base.read_state()
            self.cut_link(base)
            self.advance(base, self.stale_timeout_s * 2)
            with tc.assertRaises(HardwareError):
                base.read_state()
            with tc.assertRaises(HardwareError):
                base.send_velocity(BaseVelocity(vx_m_s=0.1))
        finally:
            base.disconnect()

    def test_failsafe_fault_latched_until_reset(self) -> None:
        from emb_core.errors import HardwareError

        tc = _as_case(self)
        base = self.make_base()
        base.connect()
        try:
            self.inject_fault(base)
            with tc.assertRaises(HardwareError):
                base.read_state()
            self.clear_fault_source(base)
            self.advance(base, 0.01)
            with tc.assertRaises(HardwareError):  # 故障源已排除，但未复位：仍锁存
                base.read_state()
            tc.assertTrue(base.reset_fault())
            base.read_state()
        finally:
            base.disconnect()

    def test_failsafe_has_disable_torque(self) -> None:
        tc = _as_case(self)
        base = self.make_base()
        tc.assertTrue(callable(getattr(base, "disable_torque", None)))


class PolicyContract:
    """`Policy` 契约。子类提供策略和一个与之匹配的示例观测。"""

    def make_policy(self) -> Policy:
        raise NotImplementedError

    def make_observation(self) -> Observation:
        raise NotImplementedError

    def test_policy_protocol(self) -> None:
        _as_case(self).assertIsInstance(self.make_policy(), Policy)

    def test_policy_chunk_matches_spec(self) -> None:
        tc = _as_case(self)
        policy = self.make_policy()
        policy.reset()
        obs = self.make_observation()
        chunk = policy.act(obs)
        tc.assertEqual(chunk.names, policy.spec.action_names)
        tc.assertEqual(chunk.horizon, policy.spec.horizon)
        tc.assertAlmostEqual(chunk.dt_s, policy.spec.dt_s)
        tc.assertAlmostEqual(chunk.stamp_s, obs.stamp_s)
        tc.assertTrue(np.all(np.isfinite(chunk.positions_rad)))

    def test_policy_reset_is_repeatable(self) -> None:
        tc = _as_case(self)
        policy = self.make_policy()
        obs = self.make_observation()
        policy.reset()
        first = policy.act(obs).positions_rad
        policy.reset()
        second = policy.act(obs).positions_rad
        np.testing.assert_allclose(first, second)
        tc.assertTrue(True)


class SafetyFilterContract:
    """`SafetyFilter` 契约。子类提供过滤器、一个合法指令和一个状态。"""

    def make_filter(self) -> SafetyFilter:
        raise NotImplementedError

    def make_state(self) -> JointState:
        raise NotImplementedError

    def make_safe_command(self) -> JointCommand:
        raise NotImplementedError

    def test_filter_protocol(self) -> None:
        _as_case(self).assertIsInstance(self.make_filter(), SafetyFilter)

    def test_filter_passes_safe_command(self) -> None:
        tc = _as_case(self)
        f = self.make_filter()
        cmd = self.make_safe_command()
        decision = f.filter(cmd, self.make_state())
        tc.assertEqual(decision.level, SafetyLevel.OK)
        np.testing.assert_allclose(decision.command.position_rad, cmd.position_rad)

    def test_filter_is_pure(self) -> None:
        tc = _as_case(self)
        f = self.make_filter()
        cmd = self.make_safe_command()
        state = self.make_state()
        a = f.filter(cmd, state)
        b = f.filter(cmd, state)
        tc.assertEqual(a.level, b.level)
        np.testing.assert_allclose(a.command.position_rad, b.command.position_rad)


class LocalizerContract:
    """`Localizer` 契约。"""

    def make_localizer(self) -> Localizer:
        raise NotImplementedError

    def test_localizer_protocol(self) -> None:
        _as_case(self).assertIsInstance(self.make_localizer(), Localizer)

    def test_localizer_estimate_format(self) -> None:
        tc = _as_case(self)
        est = self.make_localizer().latest()
        if est is None:
            return
        tc.assertEqual(np.asarray(est.T_map_body).shape, (4, 4))
        tc.assertIsInstance(est.state, TrackingState)
        rot = np.asarray(est.T_map_body)[:3, :3]
        np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-6)


class SemanticMapContract:
    """`SemanticMap` 契约。"""

    def make_map(self) -> SemanticMap:
        raise NotImplementedError

    def test_map_protocol(self) -> None:
        _as_case(self).assertIsInstance(self.make_map(), SemanticMap)

    def test_map_repeated_observation_same_object(self) -> None:
        tc = _as_case(self)
        m = self.make_map()
        a = m.observe("cup", np.array([1.0, 0.0, 0.5]), 0.0, 0.9)
        b = m.observe("cup", np.array([1.01, 0.0, 0.5]), 1.0, 0.9)
        tc.assertEqual(a, b)
        tc.assertEqual(len(m.query("cup")), 1)

    def test_map_query_by_label(self) -> None:
        tc = _as_case(self)
        m = self.make_map()
        m.observe("cup", np.array([1.0, 0.0, 0.5]), 0.0, 0.9)
        m.observe("book", np.array([3.0, 0.0, 0.5]), 0.0, 0.9)
        tc.assertEqual([o.label for o in m.query("book")], ["book"])
        tc.assertEqual(len(m.query(None)), 2)
