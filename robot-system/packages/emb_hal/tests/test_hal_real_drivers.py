"""真机驱动的协议与数据处理（不需要硬件）：底盘串口协议 + 下位机模拟器、激光重采样、电池换算。"""

from __future__ import annotations

import math
import struct
import threading
import time
import unittest

import numpy as np

from emb_core.errors import HardwareError
from emb_core.types import BaseVelocity, Pose2D
from emb_hal.real_base import (
    CMD_VEL,
    HEARTBEAT,
    ODOM,
    STATUS,
    STOP,
    BaseReportedBattery,
    FrameParser,
    SerialBase,
    crc16_ccitt,
    decode_odom,
    encode_frame,
)
from emb_hal.real_lidar import RPLidar, resample_scan


class FakeMcu:
    """下位机模拟器：收 CMD_VEL / STOP / HEARTBEAT，按速度积分里程计，周期发 ODOM / STATUS。"""

    def __init__(self, battery_mv: int = 24000, flags: int = 0) -> None:
        self._rx = FrameParser()
        self._out = bytearray()
        self._lock = threading.Lock()
        self.vel = (0.0, 0.0, 0.0)
        self.pose = [0.0, 0.0, 0.0]
        self.battery_mv, self.flags = battery_mv, flags
        self.received: list[int] = []
        self._t = time.monotonic()
        self._last_odom = 0.0

    # pyserial 风格接口
    def write(self, data: bytes) -> int:
        for ftype, payload in self._rx.feed(data):
            self.received.append(ftype)
            if ftype == CMD_VEL:
                vx, vy, wz, _seq = struct.unpack("<3fH", payload)
                self.vel = (vx, vy, wz)
            elif ftype == STOP:
                self.vel = (0.0, 0.0, 0.0)
        return len(data)

    def read(self, n: int) -> bytes:
        now = time.monotonic()
        dt, self._t = now - self._t, now
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.pose[0] += (c * self.vel[0] - s * self.vel[1]) * dt
        self.pose[1] += (s * self.vel[0] + c * self.vel[1]) * dt
        self.pose[2] += self.vel[2] * dt
        if now - self._last_odom > 0.02:
            self._last_odom = now
            with self._lock:
                self._out += encode_frame(
                    ODOM, struct.pack("<6fI", *self.pose, *self.vel, int(now * 1000) & 0xFFFFFFFF)
                )
                self._out += encode_frame(
                    STATUS, struct.pack("<HhBb", self.battery_mv, 1200, self.flags, 35)
                )
        time.sleep(0.002)
        with self._lock:
            out, self._out = bytes(self._out[:n]), self._out[n:]
        return out

    def close(self) -> None:
        pass


class ProtocolTest(unittest.TestCase):
    def test_crc_known_value(self) -> None:
        self.assertEqual(
            crc16_ccitt(b"123456789"), 0x29B1
        )  # CRC-16/CCITT-FALSE 标准校验值（与固件一致）

    def test_roundtrip_with_noise_and_corruption(self) -> None:
        p = FrameParser()
        f1 = encode_frame(ODOM, struct.pack("<6fI", 1.0, 2.0, 0.5, 0.1, 0.0, 0.2, 1234))
        f2 = bytearray(encode_frame(CMD_VEL, struct.pack("<3fH", 0.3, 0.0, 0.1, 7)))
        f2[-1] ^= 0xFF  # 坏 CRC
        stream = b"\x00\xaa\x13" + f1 + bytes(f2) + encode_frame(STOP)
        out = []
        for k in range(0, len(stream), 5):  # 分块喂入
            out += p.feed(stream[k : k + 5])
        self.assertEqual([t for t, _ in out], [ODOM, STOP])
        self.assertEqual(p.bad_frames, 1)
        pose, vel, ms = decode_odom(out[0][1])
        self.assertAlmostEqual(pose.yaw_rad, 0.5, places=6)
        self.assertEqual(ms, 1234)


class SerialBaseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mcu = FakeMcu()
        self.base = SerialBase(
            transport=self.mcu,
            holonomic=False,
            max_linear_m_s=0.4,
            command_timeout_s=0.2,
            stale_timeout_s=0.3,
        )
        self.base.connect()

    def tearDown(self) -> None:
        self.base.disconnect()

    def test_velocity_limits_and_odometry(self) -> None:
        self.base.send_velocity(BaseVelocity(1.0, 0.5, 0.2))  # 超速、差速底盘忽略 vy
        time.sleep(0.05)
        self.assertAlmostEqual(self.mcu.vel[0], 0.4, places=5)
        self.assertEqual(self.mcu.vel[1], 0.0)
        for _ in range(5):
            self.base.send_velocity(BaseVelocity(0.3, 0.0, 0.0))
            time.sleep(0.03)
        st = self.base.read_state()
        self.assertGreater(st.pose.x_m, 0.02)

    def test_host_side_timeout_sends_stop(self) -> None:
        self.base.send_velocity(BaseVelocity(0.2, 0.0, 0.0))
        time.sleep(0.45)
        self.assertIn(STOP, self.mcu.received)
        self.assertEqual(self.mcu.vel, (0.0, 0.0, 0.0))
        self.assertIn(HEARTBEAT, self.mcu.received)

    def test_reset_pose_redefines_origin(self) -> None:
        self.base.reset_pose(Pose2D(2.0, 3.0, 1.0))
        p = self.base.read_state().pose
        self.assertAlmostEqual(p.x_m, 2.0, delta=0.01)
        self.assertAlmostEqual(p.yaw_rad, 1.0, delta=0.01)

    def test_estop_flag_raises(self) -> None:
        self.mcu.flags = 0x01
        time.sleep(0.1)
        with self.assertRaises(HardwareError):
            self.base.read_state()

    def test_battery_from_status(self) -> None:
        self.mcu.battery_mv = 23100
        time.sleep(0.1)
        bat = BaseReportedBattery(self.base, v_full=25.2, v_empty=21.0)
        self.assertAlmostEqual(bat.voltage(), 23.1, places=2)
        self.assertAlmostEqual(bat.soc(), 0.5, places=2)

    def test_stale_odometry_raises(self) -> None:
        self.base._stale = 0.0
        time.sleep(0.01)
        self.base._odom = (Pose2D(0, 0, 0), BaseVelocity(), -10.0)
        with self.assertRaises(HardwareError):
            self.base.read_state()


class FakeRPLidar:
    """rplidar 驱动替身：每圈 360 点，前方 2 m 有墙（雷达角度顺时针为正）。"""

    def __init__(self) -> None:
        self.stopped = False

    def iter_scans(self, max_buf_meas: int = 3000, min_len: int = 30):  # type: ignore[no-untyped-def]
        while not self.stopped:
            scan = []
            for deg in range(360):
                a = math.radians(deg)
                # 雷达系：前方墙 x = 2 m（只在 |angle| < 60° 有回波）
                if math.cos(a) > 0.5:
                    scan.append((15, float(deg), 2000.0 / math.cos(a)))
            time.sleep(0.02)
            yield scan

    def stop(self) -> None:
        self.stopped = True


class LidarTest(unittest.TestCase):
    def test_resample_mount_offset_and_mask(self) -> None:
        grid = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        a = np.array([0.0, math.pi / 2, math.pi])
        r = np.array([2.0, 1.0, 1.0])
        out = resample_scan(
            a, r, grid, mount_xy_m=(0.1, 0.0), mask_rad=[(math.radians(170), math.radians(190))]
        )
        front = out[np.argmin(np.abs(grid))]
        self.assertAlmostEqual(float(front), 2.1, places=6)  # 雷达在中心前 0.1 m
        self.assertTrue(np.isinf(out[np.argmin(np.abs(np.abs(grid) - math.pi))]))  # 后方被遮挡屏蔽

    def test_driver_thread_and_direction(self) -> None:
        drv = FakeRPLidar()
        lid = RPLidar(driver=drv, num_beams=360, direction=-1, stale_timeout_s=0.5)
        lid.connect()
        try:
            angles, ranges = lid.read()
            front = ranges[np.argmin(np.abs(angles))]
            self.assertAlmostEqual(float(front), 2.0, delta=0.02)
            self.assertTrue(np.isinf(ranges[np.argmin(np.abs(angles - math.pi))]))
        finally:
            lid.disconnect()
        self.assertTrue(drv.stopped)


if __name__ == "__main__":
    unittest.main()
