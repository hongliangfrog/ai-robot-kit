"""故障注入（产业级清单 1.10，混沌测试）：设备包装器，按计划注入延迟、丢帧、噪声、卡死、异常、断连。

    cam = FaultyDevice(real_cam, FaultPlan([Fault("drop", 0.1), Fault("delay", 0.05, value=0.03)]), rng)
    arm = FaultyDevice(real_arm, FaultPlan([Fault("stuck", after_s=30, duration_s=2)]))

故障类型：
- `drop`：以概率 p 让读操作抛 `TimeoutError`（传感器丢帧）；
- `delay`：以概率 p 让调用多等 `value` 秒（通信抖动）；
- `noise`：读到的数组加高斯噪声 σ=`value`（传感器劣化）；
- `stuck`：在 [after_s, after_s+duration_s] 期间读操作返回第一次卡住时的旧值（冻帧 / 编码器卡死）；
- `raise`：以概率 p 抛 `HardwareError`（总线错误）；
- `disconnect`：在时间窗内所有调用抛 `HardwareError`（线缆松动）。

目的：验证健康监控能发现、安全链能兜住、任务能恢复（配合场景回归与长稳测试）。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from emb_core.errors import HardwareError

KINDS = ("drop", "delay", "noise", "stuck", "raise", "disconnect")
READ_METHODS = ("read", "read_state", "read_observation")


@dataclass(frozen=True)
class Fault:
    kind: str
    p: float = 1.0
    value: float = 0.0
    after_s: float = 0.0
    duration_s: float = float("inf")
    methods: tuple[str, ...] = READ_METHODS


@dataclass
class FaultPlan:
    faults: Sequence[Fault]
    counts: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for f in self.faults:
            if f.kind not in KINDS:
                raise ValueError(f"未知故障类型 {f.kind}，可选 {KINDS}")


class FaultyDevice:
    def __init__(
        self,
        inner: Any,
        plan: FaultPlan,
        rng: np.random.Generator | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self._plan = plan
        self._rng = rng or np.random.default_rng(0)
        self._clock = clock
        self._sleep = sleep
        self._t0 = clock()
        self._stuck: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def wrapped(*a: Any, **kw: Any) -> Any:
            return self._call(name, attr, *a, **kw)

        return wrapped

    def _active(self, f: Fault) -> bool:
        t = self._clock() - self._t0
        return f.after_s <= t <= f.after_s + f.duration_s

    def _hit(self, f: Fault) -> bool:
        return self._active(f) and self._rng.random() < f.p

    def _count(self, k: str) -> None:
        self._plan.counts[k] = self._plan.counts.get(k, 0) + 1

    def _call(self, name: str, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
        for f in self._plan.faults:
            if name not in f.methods:
                continue
            if f.kind == "disconnect" and self._active(f):
                self._count("disconnect")
                raise HardwareError(f"[注入] {name}: 设备断开")
            if f.kind == "raise" and self._hit(f):
                self._count("raise")
                raise HardwareError(f"[注入] {name}: 总线错误")
            if f.kind == "drop" and self._hit(f):
                self._count("drop")
                raise TimeoutError(f"[注入] {name}: 丢帧")
            if f.kind == "delay" and self._hit(f):
                self._count("delay")
                self._sleep(f.value)
            if f.kind == "stuck" and self._active(f):
                if name in self._stuck:
                    self._count("stuck")
                    return self._stuck[name]
        out = fn(*a, **kw)
        for f in self._plan.faults:
            if name not in f.methods:
                continue
            if f.kind == "stuck" and self._active(f):
                self._stuck.setdefault(name, out)
            elif f.kind == "stuck":
                self._stuck.pop(name, None)
            if f.kind == "noise" and self._hit(f):
                self._count("noise")
                out = _add_noise(out, f.value, self._rng)
        return out


def _add_noise(x: Any, sigma: float, rng: np.random.Generator) -> Any:
    if isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.floating):
        return x + rng.normal(0, sigma, x.shape)
    if isinstance(x, tuple) and all(isinstance(v, np.ndarray) for v in x):
        return tuple(_add_noise(v, sigma, rng) for v in x)
    if hasattr(x, "__dataclass_fields__"):
        # JointState / CameraFrame：对 position_rad / depth_m 这类浮点数组字段加噪声
        changes = {}
        for k in ("position_rad", "depth_m", "velocity_rad_s"):
            v = getattr(x, k, None)
            if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating):
                changes[k] = (v + rng.normal(0, sigma, v.shape)).astype(v.dtype)
        if changes:
            try:
                return replace(x, **changes)
            except (TypeError, ValueError):
                return x
    return x
