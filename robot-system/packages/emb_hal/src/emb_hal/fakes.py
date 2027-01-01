"""无硬件干跑（ADR-0029）：真实驱动 + 假的传输层，让上电流程在硬件到货前就能整条跑通。

与仿真（MuJoCo）不同，这里**驱动代码是真机那一份**：

| 注册名 | 真实驱动 | 假的部分 | 假的部分照着什么写 |
|---|---|---|---|
| `fake_serial_base` | `emb_hal.real_base.SerialBase`（解帧、CRC、心跳、超时停车、急停标志） | 串口对面的下位机 `FakeBaseMcu` | `firmware/base_mcu/base_controller.c`：300 ms 看门狗、加速度限幅 1.0 m/s² / 3.0 rad/s²、50 Hz ODOM、5 Hz STATUS、急停锁存直到回路恢复且收到 STOP |
| `fake_rplidar` | `emb_hal.real_lidar.RPLidar`（采集线程、方向、安装偏移、遮挡掩码、超时） | `rplidar` 驱动 `FakeRPLidarDriver` | 方形房间，按假底盘的里程计位姿光线求交 |
| `fake_so101` | `emb_hal.so101.SO101Arm`（单位换算、零位、限位裁剪、遥测、标定检查） | lerobot `SOFollower` | lerobot 0.6.1：`connect(calibrate)`、`get_observation`、`send_action`（按 `max_relative_target` 裁剪）、`bus.sync_read` |
| `fake_rgbd` | 无（RealSense 驱动依赖 pyrealsense2 管线，不可注入） | 整个相机 | `CameraFrame`：640×480 RGB + 深度（米）+ 内参 |

干跑能证明：配置能装配、设备层接口和单位对、安全链 / 急停 / 看门狗的行为对、上电分级验收脚本本身没错。
干跑**不能**证明：舵机真实跟踪精度、底盘打滑、激光噪声、相机曝光、标定数值。
"""

from __future__ import annotations

import math
import struct
import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from emb_core.clock import Clock, MonotonicClock
from emb_core.registry import BuildContext
from emb_core.types import CameraFrame, CameraIntrinsics
from emb_hal.real_base import (
    CMD_VEL,
    FLAG_ESTOP,
    ODOM,
    STATUS,
    STOP,
    FrameParser,
    SerialBase,
    encode_frame,
)
from emb_hal.real_lidar import RPLidar
from emb_hal.so101 import DEFAULT_JOINTS, SO101Arm

# 所有假设备共享的"世界"：假底盘的真实位姿给假激光求交用（一个进程一台机器人）
_WORLD: dict[str, Any] = {"pose": [0.0, 0.0, 0.0]}


def _approach(x: float, target: float, step: float) -> float:
    return min(target, x + step) if target > x else max(target, x - step)


class FakeBaseMcu:
    """下位机替身（pyserial 风格 read / write / close），行为按 firmware/base_mcu/base_controller.c。"""

    WATCHDOG_S = 0.3
    MAX_ACC = 1.0
    MAX_ALPHA = 3.0

    def __init__(self, holonomic: bool = True, battery_mv: int = 24000) -> None:
        self._rx = FrameParser()
        self._out = bytearray()
        self._lock = threading.Lock()
        self.holonomic = holonomic
        self.target = [0.0, 0.0, 0.0]
        self.cmd = [0.0, 0.0, 0.0]
        self.pose = _WORLD["pose"] = [0.0, 0.0, 0.0]
        self.battery_mv = battery_mv
        self.estop_loop_open = False  # 硬件急停回路断开（按下急停）
        self.estop_latched = False
        self.received: list[int] = []
        self._t = self._last_rx = time.monotonic()
        self._last_odom = self._last_status = 0.0

    def press_estop(self) -> None:
        self.estop_loop_open = True

    def release_estop(self) -> None:
        self.estop_loop_open = False

    def write(self, data: bytes) -> int:
        for ftype, payload in self._rx.feed(data):
            self.received.append(ftype)
            self._last_rx = time.monotonic()
            if ftype == CMD_VEL and not self.estop_latched:
                vx, vy, wz, _seq = struct.unpack("<3fH", payload)
                self.target = [vx, vy if self.holonomic else 0.0, wz]
            elif ftype == STOP:
                self.target = [0.0, 0.0, 0.0]
                if not self.estop_loop_open:
                    self.estop_latched = False  # 回路恢复 且 收到 STOP 才解除
        return len(data)

    def _step(self, now: float) -> None:
        dt, self._t = now - self._t, now
        if self.estop_loop_open:
            self.estop_latched = True
        if self.estop_latched or now - self._last_rx > self.WATCHDOG_S:
            self.target = [0.0, 0.0, 0.0]
        self.cmd[0] = _approach(self.cmd[0], self.target[0], self.MAX_ACC * dt)
        self.cmd[1] = _approach(self.cmd[1], self.target[1], self.MAX_ACC * dt)
        self.cmd[2] = _approach(self.cmd[2], self.target[2], self.MAX_ALPHA * dt)
        if self.estop_latched:
            self.cmd = [0.0, 0.0, 0.0]
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.pose[0] += (c * self.cmd[0] - s * self.cmd[1]) * dt
        self.pose[1] += (s * self.cmd[0] + c * self.cmd[1]) * dt
        self.pose[2] = math.atan2(
            math.sin(self.pose[2] + self.cmd[2] * dt), math.cos(self.pose[2] + self.cmd[2] * dt)
        )

    def read(self, n: int) -> bytes:
        now = time.monotonic()
        self._step(now)
        with self._lock:
            if now - self._last_odom >= 0.02:
                self._last_odom = now
                self._out += encode_frame(
                    ODOM, struct.pack("<6fI", *self.pose, *self.cmd, int(now * 1000) & 0xFFFFFFFF)
                )
            if now - self._last_status >= 0.2:
                self._last_status = now
                flags = FLAG_ESTOP if self.estop_latched else 0
                self._out += encode_frame(
                    STATUS, struct.pack("<HhBb", self.battery_mv, 800, flags, 35)
                )
            out, self._out = bytes(self._out[:n]), self._out[n:]
        time.sleep(0.002)
        return out

    def close(self) -> None:
        pass


class FakeRPLidarDriver:
    """`rplidar.RPLidar` 替身：10 Hz，雷达角度顺时针为正，按假底盘的位姿光线求交。

    没给地图时是方形房间（半边长 `half_m`）；给了占据栅格（`grid`，`emb_mapping.occupancy.OccupancyGrid`）时
    在地图上求交——干跑 L4 用的地图与仿真评测是同一份几何（tools/make_dryrun_map.py）。
    世界位姿 = `start_pose` ∘ 下位机里程计（假底盘没有打滑，所以里程计就是真值）。
    """

    def __init__(
        self,
        half_m: float = 2.5,
        mount_xy_m: Sequence[float] = (0.0, 0.0),
        grid: Any = None,
        start_pose: Sequence[float] = (0.0, 0.0, 0.0),
        max_range_m: float = 8.0,
    ) -> None:
        self.half = float(half_m)
        self.mount = (float(mount_xy_m[0]), float(mount_xy_m[1]))
        self.grid = grid
        self.start = tuple(float(v) for v in start_pose)
        self.max_range = float(max_range_m)
        self.stopped = False
        self._deg = np.arange(360, dtype=np.float64)

    def world_pose(self) -> tuple[float, float, float]:
        ox, oy, oyaw = self.start
        x, y, yaw = _WORLD["pose"]
        c, s = math.cos(oyaw), math.sin(oyaw)
        return ox + c * x - s * y, oy + s * x + c * y, oyaw + yaw

    def _ray(self, x: float, y: float, a: float) -> float:
        c, s = math.cos(a), math.sin(a)
        ts = []
        for d, p in ((c, x), (s, y)):
            if abs(d) > 1e-9:
                ts.append(((self.half if d > 0 else -self.half) - p) / d)
        return min(t for t in ts if t > 0)

    def _grid_ranges(self, x: float, y: float, angles: np.ndarray) -> np.ndarray:
        g = self.grid
        step = g.resolution_m / 2
        t = np.arange(step, self.max_range, step)
        px = x + np.cos(angles)[:, None] * t[None, :]
        py = y + np.sin(angles)[:, None] * t[None, :]
        ix = np.floor((px - g.origin_xy_m[0]) / g.resolution_m).astype(np.int64)
        iy = np.floor((py - g.origin_xy_m[1]) / g.resolution_m).astype(np.int64)
        h, w = g.shape
        inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        occ = np.zeros_like(inside)
        occ[inside] = g.grid[iy[inside], ix[inside]] > 0
        occ |= ~inside  # 地图外当墙
        first = np.argmax(occ, axis=1)
        hit = occ[np.arange(len(angles)), first]
        r = np.where(hit, t[first], np.inf)
        return r

    def iter_scans(self, max_buf_meas: int = 3000, min_len: int = 30):  # type: ignore[no-untyped-def]
        self.stopped = False  # 真驱动：stop() 后再次 iter_scans 会重新起转
        while not self.stopped:
            px, py, yaw = self.world_pose()
            lx = px + math.cos(yaw) * self.mount[0] - math.sin(yaw) * self.mount[1]
            ly = py + math.sin(yaw) * self.mount[0] + math.cos(yaw) * self.mount[1]
            angles = yaw - np.radians(self._deg)  # 顺时针为正
            if self.grid is not None:
                ranges = self._grid_ranges(lx, ly, angles)
            else:
                ranges = np.array([self._ray(lx, ly, float(a)) for a in angles])
            scan = [
                (15, float(d), 1000.0 * float(r))
                for d, r in zip(self._deg, ranges, strict=True)
                if np.isfinite(r)
            ]
            time.sleep(0.1)
            yield scan

    def stop(self) -> None:
        self.stopped = True


class _FakeBus:
    def __init__(self, dev: FakeSOFollower) -> None:
        self._dev = dev
        self.torque = True

    def sync_read(self, reg: str, motors: list[str] | None = None, **_: Any) -> dict[str, float]:
        names = motors or list(DEFAULT_JOINTS)
        v = {
            "Present_Temperature": 38.0,
            "Present_Voltage": 121.0,
            "Present_Current": 40.0,
            "Status": 0.0,
        }.get(reg)
        if reg == "Present_Load":
            return {
                j: 60.0 + 0.5 * abs(self._dev.target[f"{j}.pos"] - self._dev.pos[f"{j}.pos"])
                for j in names
            }
        if v is None:
            raise KeyError(reg)
        return dict.fromkeys(names, v)

    def disable_torque(self, *_: Any, **__: Any) -> None:
        self.torque = False


class FakeSOFollower:
    """lerobot 0.6 `SOFollower` 替身：位置以 ≤ 180°/s 追踪目标（LeRobot 单位：度 / 夹爪 0 ~ 100）。"""

    SPEED_DEG_S = 180.0
    instances: list[FakeSOFollower] = []  # 测试 / 演练里扮演"操作员"时找到设备对象

    def __init__(
        self, kwargs: dict[str, Any], motion_deg: float = 0.0, motion_period_s: float = 4.0
    ) -> None:
        FakeSOFollower.instances.append(self)
        self.kwargs = kwargs
        # 主臂干跑：操作员"动"主臂——各关节按相位错开的正弦摆动（幅度 motion_deg），用于录制链路演练
        self._motion = (float(motion_deg), float(motion_period_s), time.monotonic())
        self.calibration = {"dry_run": True}
        self.calibration_fpath = f"<dry-run>/{kwargs.get('id')}.json"
        self.is_calibrated = True
        self.pos = {f"{j}.pos": 0.0 for j in DEFAULT_JOINTS}
        self.pos["gripper.pos"] = 50.0
        self.target = dict(self.pos)
        self.bus = _FakeBus(self)
        self._t = time.monotonic()

    def connect(self, calibrate: bool = True) -> None:
        self._t = time.monotonic()

    def disconnect(self) -> None:
        pass

    def _advance(self) -> None:
        now = time.monotonic()
        step, self._t = self.SPEED_DEG_S * (now - self._t), now
        if not self.bus.torque:
            return
        for k, v in self.target.items():
            self.pos[k] = _approach(self.pos[k], v, step if k != "gripper.pos" else step / 1.8)

    def get_observation(self) -> dict[str, float]:
        self._advance()
        amp, period, t0 = self._motion
        if amp:
            ph = 2 * math.pi * (time.monotonic() - t0) / period
            for i, j in enumerate(DEFAULT_JOINTS):
                self.pos[f"{j}.pos"] = (
                    50.0 + 40.0 * math.sin(ph) if j == "gripper" else amp * math.sin(ph + i)
                )
        return dict(self.pos)

    get_action = get_observation

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        self._advance()
        mrt = self.kwargs.get("max_relative_target")
        out = {}
        for k, v in action.items():
            if mrt is not None:
                v = self.pos[k] + max(-mrt, min(mrt, v - self.pos[k]))
            out[k] = float(v)
        self.target.update(out)
        return out


class FakeRgbdCamera:
    """头部 RGB-D 替身：灰色地面 + 前方 1.5 m 的墙，30 fps 节拍；`read()` 不阻塞（与 RealSense 驱动一致）。"""

    def __init__(
        self,
        name: str = "head",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        clock: Clock | None = None,
        **_: Any,
    ) -> None:
        self.name = name
        self._w, self._h, self._period = int(width), int(height), 1.0 / float(fps)
        self._clock = clock or MonotonicClock()
        self.intrinsics = CameraIntrinsics(
            self._w, self._h, 0.8 * self._w, 0.8 * self._w, self._w / 2, self._h / 2
        )
        self._on = False
        self._next = 0.0
        self._latest: CameraFrame | None = None
        rng = np.random.default_rng(0)
        self._color = (110 + rng.integers(0, 30, (self._h, self._w, 3))).astype(np.uint8)
        self._depth = np.full((self._h, self._w), 1.5, np.float32)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> FakeRgbdCamera:
        return cls(clock=ctx.clock, **cfg)

    @property
    def is_connected(self) -> bool:
        return self._on

    def connect(self) -> None:
        self._on = True

    def disconnect(self) -> None:
        self._on = False

    def read(self) -> CameraFrame:
        from emb_core.errors import DeviceNotConnectedError

        if not self._on:
            raise DeviceNotConnectedError(f"相机 {self.name} 未连接")
        # 与真机驱动一样不阻塞：返回"最新一帧"，新帧按 fps 节拍产生（时间戳只在出新帧时前进）
        now = self._clock.now_s()
        if self._latest is None or now >= self._next:
            self._next = max(now, self._next) + self._period
            self._latest = CameraFrame(self._color, now, self.name, self._depth, self.intrinsics)
        return self._latest


# ---------------------------------------------------------------- 注册工厂（configs/robot/*_dryrun.yaml 引用）


def fake_serial_base(cfg: dict[str, Any], ctx: BuildContext) -> SerialBase:
    c = dict(cfg)
    mcu = FakeBaseMcu(
        holonomic=bool(c.get("holonomic", False)), battery_mv=int(c.pop("battery_mv", 24000))
    )
    return SerialBase(transport=mcu, clock=ctx.clock, **c)


def fake_rplidar(cfg: dict[str, Any], ctx: BuildContext) -> RPLidar:
    """`map`：configs/ 下的 map_server YAML（相对 config_root）；`start_pose`：机器人开机时在地图中的真实位姿。"""
    c = dict(cfg)
    grid = None
    map_ref = c.pop("map", None)
    if map_ref:
        from pathlib import Path

        from emb_mapping.occupancy import OccupancyGrid

        mp = Path(str(map_ref))
        grid = OccupancyGrid.from_pgm(
            mp if mp.is_absolute() or ctx.config_root is None else Path(ctx.config_root) / mp
        )
    drv = FakeRPLidarDriver(
        float(c.pop("room_half_m", 2.5)),
        c.get("mount_xy_m", (0.0, 0.0)),
        grid,
        c.pop("start_pose", (0.0, 0.0, 0.0)),
        float(c.get("max_range_m", 8.0)),
    )
    return RPLidar(driver=drv, clock=ctx.clock, **c)


def fake_so101(cfg: dict[str, Any], ctx: BuildContext) -> SO101Arm:
    c = dict(cfg)
    amp, period = float(c.pop("motion_deg", 0.0)), float(c.pop("motion_period_s", 4.0))
    return SO101Arm(
        clock=ctx.clock, device_factory=lambda role, kw: FakeSOFollower(kw, amp, period), **c
    )


# Registry.create 对带 from_config 的工厂调用 from_config(cfg, ctx)
fake_serial_base.from_config = fake_serial_base  # type: ignore[attr-defined]
fake_rplidar.from_config = fake_rplidar  # type: ignore[attr-defined]
fake_so101.from_config = fake_so101  # type: ignore[attr-defined]
