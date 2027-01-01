"""IMU 设备（集成待办第三轮 v1）：实现 `emb_core.interfaces.Imu`，`read()` 返回自上次调用以来的全部采样。

- `SimImu`：仿真 IMU。角速度来自底盘**真值**偏航的差分（仿真底盘 `true_pose()`），加零偏与白噪声；
  加速度只给重力（平面底盘，水平安装）。用于在仿真里走通"陀螺仪 → 融合定位"这条链，
  以及复现"轮子打滑时陀螺仪比轮速航向可靠"的场景（配合底盘 `odom_noise`）。
- 真机：厂商驱动实现同一协议（串口 / USB，按设备手册解析），注册为 `imu: <型号>` 即可，装配层不变。

`GyroYawIntegrator`：把 `Imu.read()` 的采样积分成"两次调用之间的偏航增量"，
签名与 `FusedLocalizer(gyro_dyaw=...)` 一致（没有新采样返回 None → EKF 只用轮速）。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from emb_core.errors import DeviceNotConnectedError
from emb_core.types import ImuSample, Pose2D

G = 9.81


class SimImu:
    """仿真 IMU。`yaw_source()` 返回当前真值偏航（rad）；每次 `read()` 按 `rate_hz` 补齐期间的采样。"""

    def __init__(
        self,
        yaw_source: Callable[[], float] | None = None,
        name: str = "imu",
        rate_hz: float = 200.0,
        gyro_bias_rad_s: float = 0.0,
        gyro_noise_rad_s: float = 0.0,
        seed: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.yaw_source = yaw_source
        self.rate_hz = float(rate_hz)
        self.gyro_bias = float(gyro_bias_rad_s)
        self.gyro_noise = float(gyro_noise_rad_s)
        self.clock = clock
        self._rng = np.random.default_rng(seed)
        self._connected = False
        self._last: tuple[float, float] | None = None  # (时刻, 偏航)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: Any) -> SimImu:
        """注册表入口（`robot.imu: {type: sim, gyro_bias_rad_s: 0.002}`）。

        偏航来源在构造时未知（底盘尚未组装完）：由 `ctx.extras["_base_device"]` 延迟读取，
        底盘需提供 `true_pose()`（仿真底盘）；没有时退回底盘里程计位姿。
        """
        c = {k: v for k, v in dict(cfg).items() if k != "type"}
        now = getattr(getattr(ctx, "clock", None), "now_s", None)
        if now is not None:
            c.setdefault("clock", now)
        imu = cls(**c)
        base = getattr(ctx, "extras", {}).get("_base_device")
        if base is not None:

            def yaw() -> float:
                from emb_core.devices import unwrap

                raw = unwrap(base)
                p: Pose2D = raw.true_pose() if hasattr(raw, "true_pose") else base.read_state().pose
                return float(p.yaw_rad)

            imu.yaw_source = yaw
        return imu

    def connect(self) -> None:
        self._connected = True
        self._last = None

    def disconnect(self) -> None:
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def read(self) -> Sequence[ImuSample]:
        if not self._connected:
            raise DeviceNotConnectedError(f"IMU {self.name} 未连接")
        now = float(self.clock())
        yaw = float(self.yaw_source()) if self.yaw_source is not None else 0.0
        if self._last is None:
            self._last = (now, yaw)
            return []
        t0, y0 = self._last
        self._last = (now, yaw)
        dt_total = now - t0
        if dt_total <= 0:
            return []
        n = max(1, int(round(dt_total * self.rate_hz)))
        dt = dt_total / n
        dyaw = math.atan2(math.sin(yaw - y0), math.cos(yaw - y0))
        wz_true = dyaw / dt_total  # 期间按匀速转动近似
        out = []
        for k in range(1, n + 1):
            wz = (
                wz_true
                + self.gyro_bias
                + (self._rng.normal(0.0, self.gyro_noise) if self.gyro_noise > 0 else 0.0)
            )
            out.append(ImuSample(np.array([0.0, 0.0, G]), np.array([0.0, 0.0, wz]), t0 + k * dt))
        return out


class GyroYawIntegrator:
    """`Imu.read()` → 两次调用之间的偏航增量（rad），供 `FusedLocalizer(gyro_dyaw=...)`。

    - 梯形积分 z 轴角速度；`bias_rad_s` 为已标定的陀螺零偏（`emb_mapping.imu.calibrate_static` 得到）；
    - 没有新采样返回 None（EKF 回退为轮速航向）；读 IMU 出错也返回 None 并计数（不让 IMU 故障拖垮定位）。
    """

    BIAS_LIMIT = 0.05  # rad/s：零偏估计超过它视为 IMU 异常，不再更新
    STATIC_STD = 0.01  # rad/s：一批采样角速度标准差小于它、且均值小于 2 倍当前上限 → 静止

    def __init__(
        self, imu: Any, bias_rad_s: float = 0.0, online_bias: bool = False, bias_alpha: float = 0.02
    ) -> None:
        self.imu = imu
        self.bias = float(bias_rad_s)
        self.online_bias = bool(online_bias)  # 迭代 v26：静止时在线更新零偏
        self.bias_alpha = float(bias_alpha)
        self.bias_rejects = 0
        self._prev: ImuSample | None = None
        self.errors = 0
        self.consecutive_errors = 0  # 迭代 v15：健康监控据此告警
        self.last_error = ""

    @property
    def bias_rad_s(self) -> float:
        return self.bias

    def _update_bias(self, samples: list[ImuSample]) -> None:
        if len(samples) < 5:
            return
        w = np.array([float(s.angular_velocity_rad_s[2]) for s in samples])
        if float(w.std()) > self.STATIC_STD or abs(float(w.mean())) > 2 * self.BIAS_LIMIT:
            return  # 在转 / 在颠：不更新
        est = float(w.mean())
        if abs(est) > self.BIAS_LIMIT:
            self.bias_rejects += 1  # 静止却有这么大角速度：IMU 异常，不跟着漂
            return
        self.bias += self.bias_alpha * (est - self.bias)

    def __call__(self) -> float | None:
        try:
            samples = list(self.imu.read())
        except Exception as exc:
            self.errors += 1
            self.consecutive_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        self.consecutive_errors = 0
        if not samples:
            return None
        if self.online_bias:
            self._update_bias(samples)
        total = 0.0
        prev = self._prev
        for s in samples:
            if prev is not None and s.stamp_s > prev.stamp_s:
                w0 = float(prev.angular_velocity_rad_s[2]) - self.bias
                w1 = float(s.angular_velocity_rad_s[2]) - self.bias
                total += 0.5 * (w0 + w1) * (s.stamp_s - prev.stamp_s)
            prev = s
        self._prev = prev
        return total
