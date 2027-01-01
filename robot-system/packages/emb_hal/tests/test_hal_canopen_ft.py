"""平台缺口 G6 / G8：六维力传感器（去零偏、重力辨识）、CANopen（SDO、CiA 402、底盘）。"""

from __future__ import annotations

import unittest

import numpy as np


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class FtSensorTest(unittest.TestCase):
    def test_tare_and_contact(self) -> None:
        from emb_hal.ft_sensor import SimFtSensor

        f = {"v": np.zeros(6)}
        ft = SimFtSensor(
            contact=lambda: f["v"], raw_bias=[1.0, -2.0, 3.0, 0, 0, 0], filter_tau_s=0.0
        )
        ft.connect()
        ft.tare(5)
        self.assertTrue(np.allclose(ft.read().force_n, 0.0))
        f["v"] = np.array([0.0, 0.0, 10.0, 0, 0, 0])
        self.assertAlmostEqual(float(ft.read().force_n[2]), 10.0)
        f["v"] = np.array([0.0, 0.0, 500.0, 0, 0, 0])
        ft.read()
        self.assertTrue(ft.overloaded)

    def test_gravity_identification(self) -> None:
        from emb_hal.ft_sensor import GravityCompensator

        true = GravityCompensator(0.5, np.array([0.0, 0.01, 0.05]))
        bias = np.array([0.3, -0.2, 0.1, 0.01, -0.02, 0.0])
        Rs = [_rot_x(a) for a in (0.0, 0.8, 1.6, 2.4)] + [
            np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        ]
        reads = [true.wrench(R) + bias for R in Rs]
        est, b = GravityCompensator.identify(Rs, reads)
        self.assertAlmostEqual(est.mass_kg, 0.5, places=6)
        self.assertTrue(np.allclose(est.com_m, true.com_m, atol=1e-6))
        self.assertTrue(np.allclose(b, bias, atol=1e-6))


class CanopenTest(unittest.TestCase):
    def _bus(self, ids=(1, 2)):  # type: ignore[no-untyped-def]
        from emb_hal.canopen import LoopbackBus, sim_cia402_node

        bus = LoopbackBus()
        for i in ids:
            bus.attach(sim_cia402_node(i))
        return bus

    def test_sdo_roundtrip_and_abort(self) -> None:
        from emb_core.errors import HardwareError
        from emb_hal.canopen import CanopenNode, LoopbackBus, sim_cia402_node

        bus = self._bus((5,))
        n = CanopenNode(bus, 5)
        n.sdo_write(0x6060, 0, 3, 1)
        self.assertEqual(n.sdo_read(0x6060, 0), 3)
        bus2 = LoopbackBus()
        bus2.attach(sim_cia402_node(6, accept=lambda idx, sub: False))
        with self.assertRaises(HardwareError):
            CanopenNode(bus2, 6).sdo_write(0x6060, 0, 3, 1)
        with self.assertRaises(HardwareError):
            CanopenNode(LoopbackBus(), 7).sdo_read(0x1000)  # 没有从站：超时
        with self.assertRaises(ValueError):
            CanopenNode(bus, 0)

    def test_cia402_states(self) -> None:
        from emb_hal.canopen import cia402_state

        self.assertEqual(cia402_state(0x40), "switch_on_disabled")
        self.assertEqual(cia402_state(0x21), "ready_to_switch_on")
        self.assertEqual(cia402_state(0x27), "operation_enabled")
        self.assertEqual(cia402_state(0x08), "fault")

    def test_base_enable_drive_odom_watchdog(self) -> None:
        from emb_core.base_kinematics import DiffDrive
        from emb_core.types import BaseVelocity
        from emb_hal.canopen import CanopenBase, CanopenBaseConfig

        t = {"now": 0.0}
        clock = lambda: t["now"]
        bus = self._bus()
        # watchdog_hz = 0：测试里用虚拟时钟手动驱动 poll / watchdog（后台线程用真实时间，不适合确定性测试）；
        # 虚拟从站只在收到指令时回 TPDO / 心跳（真驱动器按周期发），所以这里放宽过期与心跳时限
        base = CanopenBase(
            bus,
            DiffDrive(0.05, 0.3),
            CanopenBaseConfig(
                counts_per_rad_s=100.0,
                watchdog_hz=0.0,
                stale_timeout_s=5.0,
                heartbeat_timeout_s=5.0,
            ),
            clock=clock,
            sleep=lambda s: t.__setitem__("now", t["now"] + s),
        )
        base.connect()
        self.assertTrue(all(d.state == "operation_enabled" for d in base.drives))
        base.send_velocity(BaseVelocity(0.2, 0.0, 0.0))
        base.poll()
        t["now"] += 1.0
        st = base.read_state()
        self.assertAlmostEqual(st.velocity.vx_m_s, 0.2, places=2)
        self.assertAlmostEqual(st.pose.x_m, 0.2, places=2)
        t["now"] += 1.0  # 1 s 没有新指令
        self.assertTrue(base.watchdog())
        self.assertFalse(base.watchdog())  # 已停：不重复触发
        base.poll()
        self.assertAlmostEqual(base.read_state().velocity.vx_m_s, 0.0, places=6)
        # 总线掉线：5 s 以上没有 TPDO / 心跳 → read_state 报错（控制循环进入安全状态），并锁存
        from emb_core.errors import HardwareError

        t["now"] += 6.0
        with self.assertRaises(HardwareError):
            base.read_state()
        base.disconnect()
        self.assertFalse(base.is_connected)

    def test_drive_fault_latches_and_resets(self) -> None:
        import struct

        from emb_core.base_kinematics import DiffDrive
        from emb_core.errors import HardwareError
        from emb_core.types import BaseVelocity
        from emb_hal.canopen import CanopenBase, CanopenBaseConfig

        t = {"now": 0.0}
        bus = self._bus()
        base = CanopenBase(
            bus,
            DiffDrive(0.05, 0.3),
            CanopenBaseConfig(watchdog_hz=0.0, stale_timeout_s=5.0, heartbeat_timeout_s=5.0),
            clock=lambda: t["now"],
            sleep=lambda s: t.__setitem__("now", t["now"] + s),
        )
        base.connect()
        # 1 号驱动器报 fault（TPDO 状态字 0x08）。虚拟从站自身状态不变，故障复位时按控制字 0x80 回到 switch_on_disabled
        bus.inject(0x181, struct.pack("<Hi", 0x08, 0))
        base.poll()
        self.assertIn("驱动器故障", base.fault)
        with self.assertRaises(HardwareError):
            base.send_velocity(BaseVelocity(0.1, 0.0, 0.0))  # 锁存：不再接受运动指令
        self.assertTrue(base.reset_fault())  # 故障复位 → 重新使能
        base.send_velocity(BaseVelocity(0.1, 0.0, 0.0))
        # 刹停（快速停止）之后也必须能重新使能（CiA 402：Quick Stop Active → Disable Voltage → 正常流程）
        base._halt()
        base.poll()
        self.assertTrue(all(d.state == "quick_stop_active" for d in base.drives))
        self.assertTrue(base.reset_fault())
        base.disconnect()


if __name__ == "__main__":
    unittest.main()
