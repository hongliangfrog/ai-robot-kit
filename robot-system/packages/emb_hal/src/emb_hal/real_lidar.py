"""真机 2D 激光雷达：RPLIDAR（A1 / A2 / A3 / C1 / S 系列）驱动（ADR-0022）。实现 `emb_core.interfaces.Lidar`。

- 驱动库：`rplidar-roboticia`（`from rplidar import RPLidar`），只在 `connect()` 时导入；
- 后台线程持续读取整圈扫描，`read()` 只取最新一圈（不阻塞控制循环）；
- 输出统一为**机体系**：角度 = 安装偏航 + 方向符号 × 雷达角度（RPLIDAR 角度顺时针为正，默认 direction = -1），
  重采样到固定角度网格（与仿真 `MujocoLidar` 一致，扫描匹配和避障代码不用区分真机仿真）；
- 安装位置：`mount_xy_m` 是雷达相对底盘中心的偏移，输出前把测距换算到"从底盘中心出发"；
- 自遮挡：`mask_deg` 里的角度区间（支柱、线缆遮挡）输出 inf；
- 超过 `stale_timeout_s` 没有新一圈 → `HardwareError`。
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import ConfigError, DeviceNotConnectedError, HardwareError
from emb_core.registry import BuildContext


def resample_scan(
    meas_angles_rad: np.ndarray,
    meas_ranges_m: np.ndarray,
    grid_rad: np.ndarray,
    mount_xy_m: Sequence[float] = (0.0, 0.0),
    min_range_m: float = 0.1,
    max_range_m: float = 8.0,
    mask_rad: Sequence[tuple[float, float]] = (),
) -> np.ndarray:
    """原始测量（机体系角度、雷达为原点）→ 以底盘中心为原点、固定角度网格上的距离（每格取最近点，没有测量为 inf）。"""
    a = np.asarray(meas_angles_rad, dtype=np.float64)
    r = np.asarray(meas_ranges_m, dtype=np.float64)
    ok = np.isfinite(r) & (r >= min_range_m) & (r <= max_range_m)
    for lo, hi in mask_rad:
        rel = (a - lo) % (2 * math.pi)
        ok &= rel > ((hi - lo) % (2 * math.pi))
    a, r = a[ok], r[ok]
    # 雷达系端点 → 底盘中心系
    x = float(mount_xy_m[0]) + r * np.cos(a)
    y = float(mount_xy_m[1]) + r * np.sin(a)
    ang = np.arctan2(y, x)
    rng = np.hypot(x, y)
    out = np.full(grid_rad.shape, np.inf)
    if ang.size == 0:
        return out
    step = (grid_rad[-1] - grid_rad[0]) / max(len(grid_rad) - 1, 1)
    idx = np.round(((ang - grid_rad[0]) % (2 * math.pi)) / step).astype(np.int64) % len(grid_rad)
    np.minimum.at(out, idx, rng)
    return out


class RPLidar:
    """RPLIDAR 驱动（`lidar: {type: rplidar, port: /dev/rplidar, ...}`）。"""

    def __init__(
        self,
        port: str = "/dev/rplidar",
        baudrate: int = 115200,
        name: str = "lidar",
        num_beams: int = 360,
        mount_xy_m: Sequence[float] = (0.0, 0.0),
        mount_yaw_rad: float = 0.0,
        direction: int = -1,
        min_range_m: float = 0.12,
        max_range_m: float = 8.0,
        mask_deg: Sequence[Sequence[float]] = (),
        stale_timeout_s: float = 0.5,
        clock: Clock | None = None,
        driver: Any = None,
    ) -> None:
        if direction not in (-1, 1):
            raise ConfigError("direction 应为 1 或 -1")
        self.name = name
        self._port, self._baud = port, int(baudrate)
        self.angles_rad = np.linspace(-math.pi, math.pi, int(num_beams), endpoint=False)
        self.max_range_m = float(max_range_m)
        self._mount_xy = (float(mount_xy_m[0]), float(mount_xy_m[1]))
        self._yaw = float(mount_yaw_rad)
        self._dir = int(direction)
        self._min_r = float(min_range_m)
        self._mask = [(math.radians(float(lo)), math.radians(float(hi))) for lo, hi in mask_deg]
        self._stale = float(stale_timeout_s)
        self._clock = clock or MonotonicClock()
        self._driver = driver
        self._injected = driver  # 注入的驱动（测试 / 干跑）断开后保留，可以再次连接
        self._latest: tuple[np.ndarray, float] | None = None
        self._running = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str = ""

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> RPLidar:
        return cls(clock=ctx.clock, **cfg)

    @property
    def is_connected(self) -> bool:
        return self._running.is_set()

    def connect(self) -> None:
        if self._running.is_set():
            return
        if self._driver is None:
            try:
                from rplidar import RPLidar as _Drv
            except ImportError as exc:
                raise ConfigError("需要 rplidar 驱动：uv sync --extra robot") from exc
            try:
                self._driver = _Drv(self._port, baudrate=self._baud)
            except Exception as exc:
                raise HardwareError(f"激光雷达 {self._port} 打开失败：{exc}") from exc
        self._running.set()
        self._thread = threading.Thread(target=self._loop, name=f"{self.name}-scan", daemon=True)
        self._thread.start()
        t0 = time.monotonic()
        while self._latest is None and time.monotonic() - t0 < 5.0 and not self._error:
            time.sleep(0.02)
        if self._latest is None:
            self.disconnect()
            raise HardwareError(f"激光雷达 5 s 内没有数据：{self._error or '无响应'}")

    def _loop(self) -> None:
        try:
            for scan in self._driver.iter_scans(max_buf_meas=3000, min_len=30):
                if not self._running.is_set():
                    break
                # scan: [(quality, angle_deg, distance_mm), ...]
                arr = np.asarray(scan, dtype=np.float64)
                a = self._yaw + self._dir * np.radians(arr[:, 1])
                r = arr[:, 2] / 1000.0
                grid = resample_scan(
                    a, r, self.angles_rad, self._mount_xy, self._min_r, self.max_range_m, self._mask
                )
                self._latest = (grid, self._clock.now_s())
        except Exception as exc:  # 驱动异常：记录，read() 会因超时抛错
            self._error = f"{type(exc).__name__}: {exc}"

    def disconnect(self) -> None:
        self._running.clear()
        drv = self._driver
        if drv is not None:
            for fn in ("stop", "stop_motor", "disconnect"):
                f = getattr(drv, fn, None)
                if callable(f):
                    try:
                        f()
                    except Exception:
                        pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._driver = self._injected
        self._latest = None

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._running.is_set():
            raise DeviceNotConnectedError(f"激光雷达 {self.name} 未连接")
        lat = self._latest
        if lat is None or self._clock.now_s() - lat[1] > self._stale:
            raise HardwareError(
                f"激光雷达超过 {self._stale:.2f} s 没有新扫描：{self._error or '数据中断'}"
            )
        return self.angles_rad.copy(), lat[0].copy()
