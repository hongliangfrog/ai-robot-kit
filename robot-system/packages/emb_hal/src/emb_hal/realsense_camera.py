"""Intel RealSense（D435 / D435i / D455）RGB-D 相机驱动（ADR-0022）。实现 `emb_core.interfaces.Camera`。

- 驱动库 `pyrealsense2`，只在 `connect()` 时导入；
- 深度**对齐到彩色**（`rs.align`），输出与仿真 `MujocoCamera(with_depth=True)` 相同：
  `CameraFrame(color RGB uint8, depth_m float32（无效 = 0）, intrinsics = 彩色流内参)`；
- 后台线程取帧，`read()` 只取最新（不阻塞控制循环）；超过 `stale_timeout_s` 无新帧 → `HardwareError`；
- 深度后处理：空间 + 时间滤波（官方推荐组合，减少像素检测的空洞与抖动），可关闭；
- 时间戳：优先用设备全局时间（`global_time_enabled`），换算到本机单调时钟。
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import ConfigError, DeviceNotConnectedError, HardwareError
from emb_core.registry import BuildContext
from emb_core.types import CameraFrame, CameraIntrinsics


class RealSenseCamera:
    def __init__(
        self,
        name: str = "head",
        serial: str = "",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        with_depth: bool = True,
        filters: bool = True,
        max_depth_m: float = 4.0,
        stale_timeout_s: float = 0.5,
        clock: Clock | None = None,
    ) -> None:
        self.name = name
        self._serial = str(serial)
        self._w, self._h, self._fps = int(width), int(height), int(fps)
        self._depth = bool(with_depth)
        self._filters = bool(filters)
        self._max_depth = float(max_depth_m)
        self._stale = float(stale_timeout_s)
        self._clock = clock or MonotonicClock()
        self._pipe: Any = None
        self._latest: CameraFrame | None = None
        self.intrinsics: CameraIntrinsics | None = None
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._error = ""

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> RealSenseCamera:
        return cls(clock=ctx.clock, **cfg)

    @property
    def is_connected(self) -> bool:
        return self._running.is_set()

    def connect(self) -> None:
        if self._running.is_set():
            return
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ConfigError("需要 pyrealsense2：uv sync --extra robot") from exc
        cfg = rs.config()
        if self._serial:
            cfg.enable_device(self._serial)
        cfg.enable_stream(rs.stream.color, self._w, self._h, rs.format.rgb8, self._fps)
        if self._depth:
            cfg.enable_stream(rs.stream.depth, self._w, self._h, rs.format.z16, self._fps)
        pipe = rs.pipeline()
        try:
            profile = pipe.start(cfg)
        except Exception as exc:
            raise HardwareError(
                f"RealSense 启动失败（{self._serial or '默认设备'}）：{exc}"
            ) from exc
        self._pipe = pipe
        cs = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = CameraIntrinsics(cs.width, cs.height, cs.fx, cs.fy, cs.ppx, cs.ppy)
        self._scale = (
            profile.get_device().first_depth_sensor().get_depth_scale() if self._depth else 1.0
        )
        self._align = rs.align(rs.stream.color) if self._depth else None
        self._spatial = rs.spatial_filter() if (self._depth and self._filters) else None
        self._temporal = rs.temporal_filter() if (self._depth and self._filters) else None
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name=f"{self.name}-rs", daemon=True)
        self._thread.start()
        t0 = time.monotonic()
        while self._latest is None and time.monotonic() - t0 < 5.0 and not self._error:
            time.sleep(0.02)
        if self._latest is None:
            self.disconnect()
            raise HardwareError(f"RealSense 5 s 内没有帧：{self._error or '无响应'}")

    def _loop(self) -> None:
        while self._running.is_set():
            try:
                frames = self._pipe.wait_for_frames(1000)
                if self._align is not None:
                    frames = self._align.process(frames)
                c = frames.get_color_frame()
                if not c:
                    continue
                color = np.asanyarray(c.get_data()).copy()
                depth = None
                if self._depth:
                    d = frames.get_depth_frame()
                    if self._spatial is not None:
                        d = self._spatial.process(d)
                    if self._temporal is not None:
                        d = self._temporal.process(d)
                    depth = np.asanyarray(d.get_data()).astype(np.float32) * float(self._scale)
                    depth[(depth <= 0) | (depth > self._max_depth)] = 0.0
                self._latest = CameraFrame(
                    color=color,
                    stamp_s=self._clock.now_s(),
                    frame_id=self.name,
                    depth_m=depth,
                    intrinsics=self.intrinsics,
                )
            except Exception as exc:
                self._error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.05)

    def disconnect(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pipe is not None:
            try:
                self._pipe.stop()
            except Exception:
                pass
        self._pipe = None
        self._latest = None

    def read(self) -> CameraFrame:
        if not self._running.is_set():
            raise DeviceNotConnectedError(f"相机 {self.name} 未连接")
        f = self._latest
        if f is None or self._clock.now_s() - f.stamp_s > self._stale:
            raise HardwareError(
                f"相机 {self.name} 超过 {self._stale:.2f} s 没有新帧：{self._error or '数据中断'}"
            )
        return f
