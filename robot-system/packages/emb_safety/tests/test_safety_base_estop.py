from __future__ import annotations

import io
import time
import unittest

import numpy as np

from emb_core.clock import SimClock
from emb_core.errors import ConfigError
from emb_core.interfaces import SafetyLevel
from emb_core.types import BaseVelocity, JointCommand, JointState
from emb_hal import SimBase
from emb_safety import (
    BaseSafetyFilter,
    EffortGuard,
    JointLimitFilter,
    KeyboardEStopListener,
    SafeBase,
    SafetyChain,
    SoftwareEStop,
    build_chain,
)


class TestBaseSafetyFilter(unittest.TestCase):
    def test_speed_and_accel_limits(self) -> None:
        f = BaseSafetyFilter(max_linear_m_s=0.3, max_linear_accel_m_s2=1.0)
        d = f.filter(BaseVelocity(vx_m_s=1.0, stamp_s=0.0))
        self.assertEqual(d.level, SafetyLevel.CLAMPED)
        self.assertAlmostEqual(d.command.vx_m_s, 0.3)
        d = f.filter(BaseVelocity(vx_m_s=-0.3, stamp_s=0.1))  # 0.1 s 内最多变化 0.1 m/s
        self.assertAlmostEqual(d.command.vx_m_s, 0.2)
        self.assertIn("base_accel", d.reasons)

    def test_low_battery_latches(self) -> None:
        f = BaseSafetyFilter(min_battery_v=11.0, require_battery=True)
        self.assertEqual(f.filter(BaseVelocity(vx_m_s=0.1), battery_v=12.0).level, SafetyLevel.OK)
        d = f.filter(BaseVelocity(vx_m_s=0.1, stamp_s=0.1), battery_v=10.5)
        self.assertEqual(d.level, SafetyLevel.ESTOP)
        self.assertEqual(d.command.vx_m_s, 0.0)
        self.assertTrue(f.latched)
        self.assertEqual(
            f.filter(BaseVelocity(vx_m_s=0.1, stamp_s=0.2), 12.0).reasons, ("latched",)
        )
        f.reset()
        self.assertEqual(f.filter(BaseVelocity(stamp_s=0.3), 12.0).level, SafetyLevel.OK)

    def test_missing_battery_when_required(self) -> None:
        f = BaseSafetyFilter(min_battery_v=11.0, require_battery=True)
        self.assertEqual(f.filter(BaseVelocity()).reasons, ("base_battery_missing",))
        with self.assertRaises(ConfigError):
            BaseSafetyFilter(require_battery=True)

    def test_safe_base_wrapper(self) -> None:
        clock = SimClock()
        inner = SimBase(
            clock=clock, max_linear_m_s=1.0, max_linear_accel_m_s2=100.0, command_timeout_s=5.0
        )
        base = SafeBase(inner, BaseSafetyFilter(max_linear_m_s=0.2, max_linear_accel_m_s2=100.0))
        base.connect()
        base.send_velocity(BaseVelocity(vx_m_s=1.0, stamp_s=clock.now_s()))
        clock.advance_s(1.0)
        self.assertAlmostEqual(base.read_state().velocity.vx_m_s, 0.2, places=3)
        base.safety.trigger_estop()
        base.send_velocity(BaseVelocity(vx_m_s=1.0, stamp_s=clock.now_s()))
        self.assertAlmostEqual(base.read_state().velocity.vx_m_s, 0.0)


class TestEffortRequired(unittest.TestCase):
    def test_missing_effort_estops_when_required(self) -> None:
        state = JointState(names=("a",), position_rad=[0.0])
        cmd = JointCommand(position_rad=[0.1])
        self.assertEqual(EffortGuard([1.0]).filter(cmd, state).level, SafetyLevel.OK)
        d = EffortGuard([1.0], require_effort=True).filter(cmd, state)
        self.assertEqual(d.level, SafetyLevel.ESTOP)
        self.assertEqual(d.reasons, ("effort_missing",))

    def test_speed_scale(self) -> None:
        cfg = {"schema_version": 1, "speed_scale": 0.5, "velocity_limits": {"max_rad_s": [2.0]}}
        chain = build_chain(cfg, 0.1)
        d = chain.filter(JointCommand(position_rad=[1.0]), JointState(("a",), [0.0]))
        np.testing.assert_allclose(d.command.position_rad, [0.1])
        with self.assertRaises(ConfigError):
            build_chain({**cfg, "speed_scale": 1.5}, 0.1)


class TestSoftwareEStop(unittest.TestCase):
    def test_trigger_latches_all(self) -> None:
        a, b = (
            SafetyChain([JointLimitFilter([-1], [1])]),
            SafetyChain([JointLimitFilter([-1], [1])]),
        )
        base = BaseSafetyFilter()
        estop = SoftwareEStop([a, b], [base])
        seen: list[str] = []
        estop.on_trigger(seen.append)
        estop.trigger()
        estop.trigger()  # 重复触发无副作用
        self.assertTrue(a.latched and b.latched and base.latched)
        self.assertEqual(seen, ["software_estop"])
        d = a.filter(JointCommand(position_rad=[0.5]), JointState(("j",), [0.2]))
        self.assertTrue(d.command.hold)
        self.assertEqual(d.reasons, ("latched",))

    def test_keyboard_listener(self) -> None:
        chain = SafetyChain([JointLimitFilter([-1], [1])])
        estop = SoftwareEStop([chain])
        KeyboardEStopListener(estop, key="e", stream=io.StringIO("x\nE\n")).start()
        self.assertTrue(estop.wait(2.0))
        time.sleep(0.01)
        self.assertTrue(chain.latched)


if __name__ == "__main__":
    unittest.main()
