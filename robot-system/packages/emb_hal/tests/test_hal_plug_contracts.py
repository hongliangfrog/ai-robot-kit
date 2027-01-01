"""集成待办 P2：设备可插拔（注册表 + 配置切换）与真机底盘失效语义契约。

CanopenBase 用虚拟 CiA 402 从站跑 `RealBaseFailsafeContract`；以后新底盘驱动照此接一个子类即可。
"""

from __future__ import annotations

import importlib.util
import struct
import time
import unittest
from typing import Any

import pytest

from emb_core.testing.contracts import RealBaseFailsafeContract
from emb_core.types import BaseVelocity


class CanopenFailsafeContract(RealBaseFailsafeContract, unittest.TestCase):
    def make_base(self) -> Any:
        from emb_core.base_kinematics import DiffDrive
        from emb_hal.canopen import CanopenBase, CanopenBaseConfig, LoopbackBus, sim_cia402_node

        bus = LoopbackBus()
        for i in (1, 2):
            bus.attach(sim_cia402_node(i))
        t = {"now": 0.0}
        base = CanopenBase(
            bus,
            DiffDrive(0.05, 0.3),
            CanopenBaseConfig(
                counts_per_rad_s=100.0,
                watchdog_hz=0.0,
                cmd_timeout_s=self.cmd_timeout_s,
                stale_timeout_s=self.stale_timeout_s,
                heartbeat_timeout_s=60.0,
            ),
            clock=lambda: t["now"],
            sleep=lambda s: t.__setitem__("now", t["now"] + s),
        )
        base._t = t  # type: ignore[attr-defined]  测试用时钟句柄
        return base

    def advance(self, base: Any, dt_s: float) -> None:
        base._t["now"] += dt_s

    def cut_link(self, base: Any) -> None:
        base.bus.nodes.clear()  # 从站全部掉线：不再有 TPDO

    def inject_fault(self, base: Any) -> None:
        base.bus.inject(0x181, struct.pack("<Hi", 0x08, 0))  # 1 号驱动器状态字 = fault

    def clear_fault_source(self, base: Any) -> None:
        base.poll()  # 故障源是一次性注入的帧；这里只让底盘处理完剩余帧

    def commanded_speed(self, base: Any) -> float:
        base.poll()  # 虚拟从站：目标速度即实际速度，经 TPDO 回报
        return float(sum(abs(d.velocity_rad_s) for d in base.drives))


class _FakeSerialTransport:
    """`SerialBase` 的回环传输：`inject()` 把下位机帧放进读缓冲；`write()` 记录上位机发出的帧供断言。"""

    def __init__(self) -> None:
        self._rx = bytearray()
        self.sent: list[bytes] = []
        self.closed = False

    def inject(self, frame: bytes) -> None:
        self._rx.extend(frame)

    def read(self, n: int) -> bytes:
        if not self._rx:
            return b""
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def write(self, data: bytes) -> None:
        self.sent.append(bytes(data))

    def close(self) -> None:
        self.closed = True


class SerialBaseFailsafeContract(RealBaseFailsafeContract, unittest.TestCase):
    """P2-2：串口底盘接入同一套失效语义契约（指令超时、里程计过期、故障锁存、disable_torque）。"""

    def make_base(self) -> Any:
        from emb_core.clock import SimClock
        from emb_hal.real_base import ODOM, STATUS, BaseStatus, SerialBase, encode_frame

        clock = SimClock()
        transport = _FakeSerialTransport()
        base = SerialBase(
            transport=transport,
            clock=clock,
            command_timeout_s=self.cmd_timeout_s,
            stale_timeout_s=self.stale_timeout_s,
            heartbeat_hz=1000.0,
        )
        base._clock_handle = clock  # type: ignore[attr-defined]  测试用时钟句柄
        base._encode_odom = lambda: encode_frame(  # type: ignore[attr-defined]
            ODOM, struct.pack("<6fI", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, int(clock.now_s() * 1000))
        )

        def encode_status(st: BaseStatus | None = None) -> bytes:
            st = st or BaseStatus()
            return encode_frame(
                STATUS,
                struct.pack(
                    "<HhBb", 0, 0, (0x01 if st.estop else 0) | (0x02 if st.motor_fault else 0), 0
                ),
            )

        base._encode_status = encode_status  # type: ignore[attr-defined]
        transport.inject(base._encode_odom())  # type: ignore[attr-defined]  connect() 等第一帧里程计
        return base

    def advance(self, base: Any, dt_s: float) -> None:
        base._clock_handle.advance_s(dt_s)  # type: ignore[attr-defined]
        base._transport.inject(base._encode_odom())  # type: ignore[attr-defined]  维持里程计新鲜（除 cut_link）
        time.sleep(0.01)  # 让收发线程有机会处理注入的帧

    def cut_link(self, base: Any) -> None:
        pass  # 之后不再 inject 里程计帧即视为掉线（advance 只在这里跳过 inject）

    def inject_fault(self, base: Any) -> None:
        from emb_hal.real_base import BaseStatus

        base._transport.inject(base._encode_odom())  # type: ignore[attr-defined]
        base._transport.inject(base._encode_status(BaseStatus(motor_fault=True)))  # type: ignore[attr-defined]
        time.sleep(0.01)

    def clear_fault_source(self, base: Any) -> None:
        base._transport.inject(base._encode_odom())  # type: ignore[attr-defined]
        base._transport.inject(base._encode_status())  # type: ignore[attr-defined]  flags 全清
        time.sleep(0.01)

    def commanded_speed(self, base: Any) -> float:
        time.sleep(0.01)  # 让收发线程处理完 send_velocity / stop 写出的帧
        for frame in reversed(base._transport.sent):
            if len(frame) >= 4 and frame[2] == 0x01:  # SYNC(2) type(1) len(1) | 最近一条 CMD_VEL
                vx, vy, wz, _seq = struct.unpack("<3fH", frame[4 : 4 + 14])
                return float(abs(vx) + abs(vy) + abs(wz))
            if len(frame) >= 4 and frame[2] == 0x02:  # STOP：视为速度 0
                return 0.0
        return 0.0

    def test_failsafe_stale_data_raises(self) -> None:
        # 覆盖基类：SerialBase 的 cut_link 是"不再注入"，需要先建立一次有效里程计再停止喂帧
        from emb_core.errors import HardwareError

        tc = self
        base = self.make_base()
        base.connect()
        try:
            base.read_state()
            for _ in range(3):
                self.advance(base, self.stale_timeout_s / 4)  # 期间正常 inject，里程计保持新鲜
            base.read_state()
            self.cut_link(base)
            base._clock_handle.advance_s(self.stale_timeout_s * 2)  # type: ignore[attr-defined]  不再 inject
            time.sleep(0.02)
            with tc.assertRaises(HardwareError):
                base.read_state()
            with tc.assertRaises(HardwareError):
                base.send_velocity(BaseVelocity(vx_m_s=0.1))
        finally:
            base.disconnect()


_MJ_XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="chassis">
      <joint name="base_x" type="slide" axis="1 0 0" damping="5" armature="1"/>
      <joint name="base_y" type="slide" axis="0 1 0" damping="5" armature="1"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" damping="2" armature="0.5"/>
      <geom type="cylinder" size="0.25 0.15" pos="0 0 0.17" mass="25"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="base_x" joint="base_x" kv="800" forcerange="-400 400" ctrlrange="-1 1"/>
    <velocity name="base_y" joint="base_y" kv="800" forcerange="-400 400" ctrlrange="-1 1"/>
    <velocity name="base_yaw" joint="base_yaw" kv="120" forcerange="-150 150" ctrlrange="-2 2"/>
  </actuator>
</mujoco>
"""


@pytest.mark.sim
@unittest.skipUnless(importlib.util.find_spec("mujoco") is not None, "未安装 mujoco")
class MujocoFailsafeContract(RealBaseFailsafeContract, unittest.TestCase):
    """第三轮 v2：仿真底盘跑同一套失效语义（故障由 inject_fault 注入）。

    "驱动器数据过期"在仿真里不存在（物理引擎总是有数据），对应用例改为断言故障锁存同样拦截读写。
    """

    def make_base(self) -> Any:
        import tempfile
        from pathlib import Path

        from emb_core.clock import SimClock
        from emb_hal.mujoco import MujocoBase, SimCache

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        xml = Path(tmp.name) / "m.xml"
        xml.write_text(_MJ_XML, encoding="utf-8")
        clock = SimClock()
        base = MujocoBase(str(xml), clock=clock, command_timeout_s=self.cmd_timeout_s)
        base._cache = SimCache({}, {})
        base._clock_handle = clock  # type: ignore[attr-defined]
        return base

    def advance(self, base: Any, dt_s: float) -> None:
        base._clock_handle.advance_s(dt_s)

    def cut_link(self, base: Any) -> None:
        base.inject_fault("link_lost")

    def inject_fault(self, base: Any) -> None:
        base.inject_fault("motor_fault")

    def clear_fault_source(self, base: Any) -> None:
        pass

    def commanded_speed(self, base: Any) -> float:
        c = base._cmd
        return float(abs(c.vx_m_s) + abs(c.vy_m_s) + abs(c.wz_rad_s))

    def test_failsafe_cmd_timeout_stops(self) -> None:
        # 仿真时间只在读写时推进：先推进时钟再调用 watchdog（内部用 sim.data.time 判超时）
        from emb_core.types import BaseVelocity as _V

        base = self.make_base()
        base.connect()
        try:
            base.send_velocity(_V(vx_m_s=0.2))
            self.assertGreater(self.commanded_speed(base), 0.0)
            self.advance(base, self.cmd_timeout_s * 2)
            base.read_state()  # 推进物理到当前时刻
            base.watchdog()
            self.assertAlmostEqual(self.commanded_speed(base), 0.0)
            self.assertLess(abs(base.read_state().velocity.vx_m_s), 0.05)
        finally:
            base.disconnect()


class RegistryTest(unittest.TestCase):
    def _registry(self):  # type: ignore[no-untyped-def]
        from emb_core.registry import Registry
        from emb_hal.plugins import register

        reg = Registry()
        register(reg)
        return reg

    def _ctx(self, reg):  # type: ignore[no-untyped-def]
        from emb_core.clock import SimClock
        from emb_core.registry import BuildContext

        return BuildContext(registry=reg, clock=SimClock())

    def test_canopen_base_from_config_loopback(self) -> None:
        reg = self._registry()
        base = reg.create(
            "base",
            {
                "type": "canopen",
                "bus": {"interface": "loopback"},
                "kinematics": {"type": "diff", "wheel_radius": 0.05, "track": 0.3},
                "node_ids": [1, 2],
                "watchdog_hz": 0,
            },
            self._ctx(reg),
        )
        from emb_hal.canopen import CanopenBase

        self.assertIsInstance(base, CanopenBase)
        self.assertEqual(base.cfg.node_ids, (1, 2))
        self.assertAlmostEqual(base.model.track, 0.3)

    def test_canopen_unknown_field_rejected(self) -> None:
        from emb_core.errors import ConfigError

        reg = self._registry()
        with self.assertRaises(ConfigError):
            reg.create(
                "base",
                {
                    "type": "canopen",
                    "bus": {"interface": "loopback"},
                    "kinematics": {"type": "diff", "wheel_radius": 0.05, "track": 0.3},
                    "cmd_timout_s": 0.3,
                },
                self._ctx(reg),
            )
        with self.assertRaises(ConfigError):
            reg.create(
                "base",
                {
                    "type": "canopen",
                    "bus": {"interface": "loopback"},
                    "kinematics": {"type": "tank"},
                },
                self._ctx(reg),
            )

    def test_ft_sensor_registered_and_assembled(self) -> None:
        from emb_hal.robot import RobotAssembly

        reg = self._registry()
        robot = RobotAssembly.from_config(
            {"base": {"type": "sim_base"}, "ft_sensors": {"left_wrist": {"type": "sim"}}},
            self._ctx(reg),
        )
        self.assertEqual(sorted(robot.ft_sensors), ["left_wrist"])
        ft = robot.ft_sensors["left_wrist"]
        ft.connect()
        w = ft.read()
        self.assertEqual(w.force_n.shape, (3,))
        self.assertEqual(
            dict(
                RobotAssembly.from_config({"base": {"type": "sim_base"}}, self._ctx(reg)).ft_sensors
            ),
            {},
        )


if __name__ == "__main__":
    unittest.main()
