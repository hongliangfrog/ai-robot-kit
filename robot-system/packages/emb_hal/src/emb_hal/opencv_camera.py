"""USB 相机适配器（OpenCV）。

**状态：未验证。** 安装 `uv sync --extra opencv` 后在真机上核对。

- 后台采集线程持续读取，`read()` 只取最新帧，**不阻塞控制循环**（多相机不会串行等待）。
- 输出 RGB（OpenCV 默认 BGR，这里转换）。
- 时间戳取采集完成时刻的单调时钟减去 `latency_s`；USB 相机没有硬件时间戳，存在固定延迟，
  需要精确对齐时按方案 6.4.3 标定延迟。
- `read()` 在 `stale_timeout_s` 内没有新帧时抛 `HardwareError`（相机掉线），让控制循环进入安全状态。
- 可选加载 `configs/calib/` 中的内参文件。
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import ConfigError, DeviceNotConnectedError, HardwareError
from emb_core.registry import BuildContext
from emb_core.types import CameraFrame, CameraIntrinsics


def load_intrinsics(path: Path) -> CameraIntrinsics:
    """读取内参文件：width height fx fy cx cy [distortion]。"""
    if not path.is_file():
        raise ConfigError(f"内参文件不存在：{path}")
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return CameraIntrinsics(
            width=int(d["width"]),
            height=int(d["height"]),
            fx=float(d["fx"]),
            fy=float(d["fy"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
            distortion=tuple(float(v) for v in d.get("distortion", ())),
        )
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"内参文件字段缺失 {path}：{exc}") from exc


@dataclass
class CaptureStats:
    frames: int = 0
    read_failures: int = 0
    reads: int = 0
    repeated_reads: int = 0  # read() 返回了上次已经返回过的帧（相机帧率低于控制频率）


def _open_cv2_capture(index: int | str, width: int, height: int, fps: float) -> Any:
    import cv2

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise HardwareError(f"无法打开相机（{index}）")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 只保留最新帧，降低延迟
    return cap


def _bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(bgr[:, :, ::-1])


class OpenCVCamera:
    """OpenCV VideoCapture 相机（后台线程采集）。

    `capture_factory(index, width, height, fps)` 可注入（测试用假相机），返回对象需要有
    `read() -> (ok, bgr)` 和 `release()`。
    """

    def __init__(
        self,
        name: str = "camera",
        index: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        latency_s: float = 0.0,
        intrinsics_file: str | None = None,
        first_frame_timeout_s: float = 3.0,
        stale_timeout_s: float = 0.5,
        clock: Clock | None = None,
        capture_factory: Callable[[int | str, int, int, float], Any] | None = None,
    ) -> None:
        self.name = name
        self._index = index
        self._w, self._h, self._fps = int(width), int(height), float(fps)
        self._latency = float(latency_s)
        self._first_timeout = float(first_frame_timeout_s)
        self._stale_timeout = float(stale_timeout_s)
        self._clock = clock or MonotonicClock()
        self._factory = capture_factory or _open_cv2_capture
        self.intrinsics = load_intrinsics(Path(intrinsics_file)) if intrinsics_file else None
        self._cap: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._frame: CameraFrame | None = None
        self._seq = 0
        self._last_read_seq = -1
        self.stats = CaptureStats()

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> OpenCVCamera:
        params = dict(cfg)
        if params.get("intrinsics_file"):
            params["intrinsics_file"] = str(ctx.resolve_path(params["intrinsics_file"]))
        return cls(clock=ctx.clock, **params)

    @property
    def is_connected(self) -> bool:
        return self._cap is not None

    def connect(self) -> None:
        if self._cap is not None:
            return
        try:
            self._cap = self._factory(self._index, self._w, self._h, self._fps)
        except HardwareError as exc:
            raise HardwareError(f"相机 {self.name}：{exc}") from exc
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name=f"camera-{self.name}", daemon=True)
        self._thread.start()
        with self._cond:
            if not self._cond.wait_for(
                lambda: self._frame is not None, timeout=self._first_timeout
            ):
                self.disconnect()
                raise HardwareError(f"相机 {self.name} 在 {self._first_timeout} s 内没有输出第一帧")

    def _loop(self) -> None:
        cap = self._cap
        while not self._stop.is_set() and cap is not None:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                self.stats.read_failures += 1
                self._stop.wait(0.005)
                continue
            stamp = self._clock.now_s() - self._latency
            frame = CameraFrame(
                color=_bgr_to_rgb(np.asarray(bgr)),
                stamp_s=stamp,
                frame_id=self.name,
                intrinsics=self.intrinsics,
            )
            with self._cond:
                self._frame = frame
                self._seq += 1
                self.stats.frames += 1
                self._cond.notify_all()

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        with self._cond:
            self._frame = None

    def read(self) -> CameraFrame:
        if self._cap is None:
            raise DeviceNotConnectedError(f"相机 {self.name} 未连接")
        with self._cond:
            frame, seq = self._frame, self._seq
        if frame is None:
            raise HardwareError(f"相机 {self.name} 没有可用的帧")
        age = self._clock.now_s() - (frame.stamp_s + self._latency)
        if age > self._stale_timeout:
            raise HardwareError(f"相机 {self.name} 已 {age:.2f} s 没有新帧（掉线或 USB 带宽不足）")
        self.stats.reads += 1
        if seq == self._last_read_seq:
            self.stats.repeated_reads += 1
        self._last_read_seq = seq
        return frame
