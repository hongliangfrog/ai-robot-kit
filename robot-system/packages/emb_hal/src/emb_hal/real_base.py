"""真机底盘：串口协议驱动（ADR-0022）。实现 `emb_core.interfaces.Base`，另提供电池读数。

适用：自制 / 开源底盘（XLeRobot、LeKiwi 类全向轮，或两轮差速）+ 下位机（STM32 / ESP32 / Arduino）。
下位机负责电机闭环（轮速 PID）和轮式里程计积分，上位机只发机体系速度、收里程计。

## 帧格式（小端）

    0xAA 0x55 | type u8 | len u8 | payload (len 字节) | crc16 u16（CRC-16/CCITT-FALSE，覆盖 type..payload）

| type | 方向 | payload |
|---|---|---|
| 0x01 CMD_VEL | 上→下 | vx f32 (m/s), vy f32 (m/s，差速底盘忽略), wz f32 (rad/s), seq u16 |
| 0x02 STOP | 上→下 | 空；立即刹停 |
| 0x03 HEARTBEAT | 上→下 | seq u16；下位机 `watchdog_ms` 内收不到任何指令即自行刹停（硬件看门狗，最后一道防线） |
| 0x81 ODOM | 下→上 | x f32, y f32, yaw f32 (odom 系), vx f32, vy f32, wz f32, stamp_ms u32（下位机时钟） |
| 0x82 STATUS | 下→上 | battery_mv u16, current_ma i16, flags u8（见下）, temp_c i8 |

STATUS flags：bit0 急停按下、bit1 电机故障、bit2 充电中、bit3 过流。

下位机参考实现见 `firmware/base_mcu/`（协议与本文件保持一致；改协议同时改两边并加版本号）。

## 安全设计

- 速度指令先经上层 `SafeBase`（限速、限加速度、低电量急停），这里再做一次硬限幅；
- 上位机超过 `command_timeout_s` 没有新指令时主动发 STOP；下位机有独立看门狗；
- 下位机报告"急停按下 / 电机故障 / 过流"时 `read_state()` 抛 `HardwareError`（控制循环进入安全状态）；
- 超过 `stale_timeout_s` 收不到 ODOM 视为掉线，抛 `HardwareError`。
"""

from __future__ import annotations

import math
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import ConfigError, DeviceNotConnectedError, HardwareError
from emb_core.registry import BuildContext
from emb_core.types import BaseState, BaseVelocity, Pose2D

SYNC = b"\xaa\x55"
CMD_VEL, STOP, HEARTBEAT = 0x01, 0x02, 0x03
ODOM, STATUS = 0x81, 0x82
FLAG_ESTOP, FLAG_MOTOR_FAULT, FLAG_CHARGING, FLAG_OVERCURRENT = 0x01, 0x02, 0x04, 0x08


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def encode_frame(ftype: int, payload: bytes = b"") -> bytes:
    if len(payload) > 255:
        raise ValueError("payload 过长")
    body = bytes([ftype, len(payload)]) + payload
    return SYNC + body + struct.pack("<H", crc16_ccitt(body))


class FrameParser:
    """流式解帧：喂任意长度的字节，吐出校验通过的 (type, payload)；坏帧丢弃并计数。"""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.bad_frames = 0

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self._buf.extend(data)
        out: list[tuple[int, bytes]] = []
        while True:
            i = self._buf.find(SYNC)
            if i < 0:
                self._buf = self._buf[-1:]  # 可能是半个同步头
                return out
            if i > 0:
                del self._buf[:i]
            if len(self._buf) < 4:
                return out
            n = self._buf[3]
            total = 2 + 2 + n + 2
            if len(self._buf) < total:
                return out
            body = bytes(self._buf[2 : 4 + n])
            (crc,) = struct.unpack("<H", self._buf[4 + n : total])
            if crc == crc16_ccitt(body):
                out.append((body[0], body[2:]))
                del self._buf[:total]
            else:
                self.bad_frames += 1
                del self._buf[:2]  # 跳过这个同步头继续找


@dataclass
class BaseStatus:
    battery_v: float = float("nan")
    current_a: float = float("nan")
    estop: bool = False
    motor_fault: bool = False
    charging: bool = False
    overcurrent: bool = False
    temp_c: float = float("nan")
    stamp_s: float = -math.inf


def decode_odom(payload: bytes) -> tuple[Pose2D, BaseVelocity, int]:
    x, y, yaw, vx, vy, wz, ms = struct.unpack("<6fI", payload)
    return Pose2D(x, y, yaw), BaseVelocity(vx, vy, wz), ms


def decode_status(payload: bytes) -> BaseStatus:
    mv, ma, flags, temp = struct.unpack("<HhBb", payload)
    return BaseStatus(
        mv / 1000.0,
        ma / 1000.0,
        bool(flags & FLAG_ESTOP),
        bool(flags & FLAG_MOTOR_FAULT),
        bool(flags & FLAG_CHARGING),
        bool(flags & FLAG_OVERCURRENT),
        float(temp),
    )


class SerialBase:
    """串口底盘驱动。`transport` 可注入（测试用回环 / 下位机模拟器）；默认用 pyserial 打开 `port`。"""

    def __init__(
        self,
        port: str = "/dev/robot_base",
        baudrate: int = 115200,
        name: str = "base",
        holonomic: bool = False,
        max_linear_m_s: float = 0.5,
        max_angular_rad_s: float = 1.5,
        command_timeout_s: float = 0.5,
        stale_timeout_s: float = 0.3,
        heartbeat_hz: float = 20.0,
        transport: Any = None,
        clock: Clock | None = None,
    ) -> None:
        self.name = name
        self._port, self._baud = port, int(baudrate)
        self._holonomic = bool(holonomic)
        self._vmax, self._wmax = float(max_linear_m_s), float(max_angular_rad_s)
        self._cmd_timeout = float(command_timeout_s)
        self._stale = float(stale_timeout_s)
        self._hb_period = 1.0 / float(heartbeat_hz)
        self._transport = transport
        self._injected = transport  # 注入的传输层（测试 / 干跑）断开后保留，可以再次连接
        self._clock = clock or MonotonicClock()
        self._parser = FrameParser()
        self._lock = threading.Lock()
        self._odom: tuple[Pose2D, BaseVelocity, float] | None = None
        self._status = BaseStatus()
        self._seq = 0
        self._last_cmd_s = -math.inf
        self._stopped = True
        self._rx: threading.Thread | None = None
        self._running = threading.Event()
        self._pose_offset = Pose2D(0.0, 0.0, 0.0)  # reset_pose 用：odom → 上层看到的位姿
        self.fault = ""  # 加固（P2-2）：与 CanopenBase 同语义——锁存，需 reset_fault() 清除

    def disable_torque(self) -> None:
        """停止类别 0（`stop_policy.make_stop_manager`）：立即刹停。串口协议没有单独的下电指令。"""
        self.stop()

    def reset_fault(self) -> bool:
        """人工复位：故障源已排除（急停释放、电机故障 / 过流清除、里程计恢复更新）才允许清锁存。"""
        st = self._status
        od = self._odom
        now = self._clock.now_s()
        if st.estop or st.motor_fault or st.overcurrent:
            return False
        if od is None or now - od[2] > self._stale:
            return False  # 里程计仍未恢复：保持锁存
        self.fault = ""
        return True

    def watchdog(self) -> bool:
        """指令超时刹停（供不启动后台收发线程的测试 / 契约调用；正常运行由 `_rx_loop` 的心跳周期驱动）。

        返回是否本次触发了停车。
        """
        now = self._clock.now_s()
        if not self._stopped and now - self._last_cmd_s > self._cmd_timeout:
            self.stop()
            return True
        return False

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> SerialBase:
        return cls(clock=ctx.clock, **cfg)

    # ---------------------------------------------------------------- 生命周期

    @property
    def is_connected(self) -> bool:
        return self._running.is_set()

    def connect(self) -> None:
        if self._running.is_set():
            return
        if self._transport is None:
            try:
                import serial  # pyserial
            except ImportError as exc:
                raise ConfigError("需要 pyserial：uv sync --extra robot") from exc
            try:
                self._transport = serial.Serial(self._port, self._baud, timeout=0.02)
            except Exception as exc:
                raise HardwareError(f"底盘串口 {self._port} 打开失败：{exc}") from exc
        self._running.set()
        self._rx = threading.Thread(target=self._rx_loop, name=f"{self.name}-rx", daemon=True)
        self._rx.start()
        # 等第一帧里程计（确认下位机在线）
        t0 = time.monotonic()
        while self._odom is None and time.monotonic() - t0 < 2.0:
            time.sleep(0.01)
        if self._odom is None:
            self.disconnect()
            raise HardwareError(
                f"底盘 {self._port} 2 s 内没有里程计数据（下位机未运行或波特率不对）"
            )

    def disconnect(self) -> None:
        if self._transport is not None and self._running.is_set():
            try:
                self._write(encode_frame(STOP))
            except Exception:  # 断开路径上尽力而为
                pass
        self._running.clear()
        if self._rx is not None:
            self._rx.join(timeout=1.0)
            self._rx = None
        close = getattr(self._transport, "close", None)
        if callable(close):
            close()
        self._transport = self._injected
        self._odom = None

    # ---------------------------------------------------------------- 收发

    def _write(self, frame: bytes) -> None:
        with self._lock:
            self._transport.write(frame)

    def _rx_loop(self) -> None:
        last_hb = 0.0
        while self._running.is_set():
            try:
                data = self._transport.read(256)
            except Exception:
                data = b""
            now = self._clock.now_s()
            for ftype, payload in self._parser.feed(data or b""):
                try:
                    if ftype == ODOM and len(payload) == 28:
                        pose, vel, _ms = decode_odom(payload)
                        self._odom = (pose, vel, now)
                    elif ftype == STATUS and len(payload) == 6:
                        st = decode_status(payload)
                        st.stamp_s = now
                        self._status = st
                except struct.error:
                    self._parser.bad_frames += 1
            # 心跳 + 上位机侧指令超时刹停
            if now - last_hb >= self._hb_period:
                last_hb = now
                try:
                    if not self._stopped and now - self._last_cmd_s > self._cmd_timeout:
                        self._write(encode_frame(STOP))
                        self._stopped = True
                    self._write(encode_frame(HEARTBEAT, struct.pack("<H", self._seq & 0xFFFF)))
                except Exception:
                    pass
            if not data:
                time.sleep(0.002)

    def _require(self) -> tuple[Pose2D, BaseVelocity, float]:
        if not self._running.is_set():
            raise DeviceNotConnectedError(f"底盘 {self.name} 未连接")
        if self.fault:
            raise HardwareError(f"底盘 {self.name} 故障锁存：{self.fault}（人工复位 reset_fault）")
        od = self._odom
        now = self._clock.now_s()
        if od is None or now - od[2] > self._stale:
            self.fault = "里程计超时"
            raise HardwareError(
                f"底盘 {self.name} 里程计超过 {self._stale:.2f} s 未更新（串口掉线？）"
            )
        st = self._status
        if st.estop:
            self.fault = "硬件急停已按下"
            raise HardwareError("底盘硬件急停已按下")
        if st.motor_fault or st.overcurrent:
            self.fault = f"电机故障（fault={st.motor_fault}, overcurrent={st.overcurrent}）"
            raise HardwareError(
                f"底盘电机故障（fault={st.motor_fault}, overcurrent={st.overcurrent}）"
            )
        return od

    # ---------------------------------------------------------------- Base 接口

    def read_state(self) -> BaseState:
        pose, vel, stamp = self._require()
        return BaseState(pose=self._pose_offset.compose(pose), velocity=vel, stamp_s=stamp)

    def send_velocity(self, cmd: BaseVelocity) -> None:
        self._require()
        vx, vy = cmd.vx_m_s, (cmd.vy_m_s if self._holonomic else 0.0)
        lin = math.hypot(vx, vy)
        k = min(1.0, self._vmax / lin) if lin > 0 else 1.0
        wz = max(-self._wmax, min(self._wmax, cmd.wz_rad_s))
        self._seq += 1
        self._write(
            encode_frame(CMD_VEL, struct.pack("<3fH", vx * k, vy * k, wz, self._seq & 0xFFFF))
        )
        self._last_cmd_s = self._clock.now_s()
        self._stopped = False

    def stop(self) -> None:
        if self._transport is not None:
            self._write(encode_frame(STOP))
        self._stopped = True

    def reset_pose(self, pose: Pose2D | None = None) -> None:
        """把当前里程计位姿定义为 `pose`（不移动底盘；仿真中的"放到某处"在真机上等价于重新定义原点）。"""
        od = self._odom
        if od is None:
            return
        p = pose or Pose2D(0.0, 0.0, 0.0)
        self._pose_offset = p.compose(od[0].inverse())

    @property
    def status(self) -> BaseStatus:
        return self._status

    @property
    def bad_frames(self) -> int:
        return self._parser.bad_frames


class BaseReportedBattery:
    """底盘下位机上报的电池（`robot.battery: {type: base_reported, v_full, v_empty}`，实现 `Battery`）。

    电量按电压线性估算（锂电 6S：25.2 V 满、21.0 V 空）；有库仑计的 BMS 应换成专用适配器。
    """

    def __init__(self, base: Any, v_full: float = 25.2, v_empty: float = 21.0) -> None:
        self._base = base
        self.v_full, self.v_empty = float(v_full), float(v_empty)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> BaseReportedBattery:
        base = ctx.extras.get("_base_device")
        if base is None or not hasattr(getattr(base, "inner", base), "status"):
            raise ConfigError("base_reported 电池需要上报状态的底盘（serial_diff）")
        return cls(base, **cfg)

    def _st(self) -> BaseStatus:
        st: BaseStatus = getattr(self._base, "inner", self._base).status
        return st

    def voltage(self) -> float:
        v = self._st().battery_v
        return v if math.isfinite(v) else self.v_full  # 还没收到状态帧时不误报低电量

    def soc(self) -> float:
        return min(1.0, max(0.0, (self.voltage() - self.v_empty) / (self.v_full - self.v_empty)))

    @property
    def charging(self) -> bool:
        return self._st().charging
