"""合成图像相机（仿真 / 测试用）。

生成确定性的合成图像：背景渐变 + 随时间移动的方块，并可附带平面深度图。
不做真实渲染；需要物理渲染时使用 `emb_hal.mujoco`。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import DeviceNotConnectedError, ValidationError
from emb_core.registry import BuildContext
from emb_core.types import CameraFrame, CameraIntrinsics


class SimCamera:
    """合成图像相机。"""

    def __init__(
        self,
        name: str = "camera",
        width: int = 64,
        height: int = 48,
        with_depth: bool = False,
        depth_m: float = 1.0,
        hfov_rad: float = 1.2,
        clock: Clock | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValidationError(f"图像尺寸必须为正：{width}x{height}")
        self.name = name
        self._width = int(width)
        self._height = int(height)
        self._with_depth = bool(with_depth)
        self._depth_m = float(depth_m)
        self._clock = clock or MonotonicClock()
        fx = (width / 2.0) / np.tan(hfov_rad / 2.0)
        self.intrinsics = CameraIntrinsics(width, height, fx, fx, width / 2.0, height / 2.0)
        self._connected = False
        yy, xx = np.mgrid[0:height, 0:width]
        self._background = np.stack(
            [
                (xx * 255 // max(width - 1, 1)).astype(np.uint8),
                (yy * 255 // max(height - 1, 1)).astype(np.uint8),
                np.full((height, width), 64, dtype=np.uint8),
            ],
            axis=-1,
        )

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> SimCamera:
        return cls(clock=ctx.clock, **cfg)

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def read(self) -> CameraFrame:
        if not self._connected:
            raise DeviceNotConnectedError(f"相机 {self.name} 未连接")
        stamp = self._clock.now_s()
        img = self._background.copy()
        size = max(2, min(self._width, self._height) // 6)
        cx = int((np.sin(stamp) * 0.5 + 0.5) * (self._width - size))
        cy = int((np.cos(stamp) * 0.5 + 0.5) * (self._height - size))
        img[cy : cy + size, cx : cx + size] = (255, 255, 255)
        depth = (
            np.full((self._height, self._width), self._depth_m, dtype=np.float32)
            if self._with_depth
            else None
        )
        return CameraFrame(
            color=img, stamp_s=stamp, frame_id=self.name, depth_m=depth, intrinsics=self.intrinsics
        )
