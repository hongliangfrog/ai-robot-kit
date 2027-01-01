"""安全监督（差距 §2 实时与安全隔离）：与业务逻辑隔离的"最后一道软件防线"，可作为独立进程运行。

现状问题：安全链与规划、感知、大模型调用在同一个 Python 进程里；上层卡住（GIL、网络、死循环）时，
没有独立的东西能保证机器人停下。顶级系统的做法是把安全逻辑放到**独立、简单、确定的**控制器上。

本模块是那个控制器的软件实现（真机上作为独立进程运行，最终应移到独立 MCU / 安全 PLC）：

- **心跳看门狗**：上层必须周期性发送心跳（带序号），超过 `heartbeat_timeout_s` 没收到 → 所有执行器保持 / 底盘刹停，
  并锁存 `heartbeat_lost`；
- **指令复核**：上层下发的每条关节 / 底盘指令再过一遍独立的限位、速度检查（不信任上层的安全链）；
- **人员接近降速**：订阅激光，按 `proximity.speed_scale` 缩放底盘允许速度；
- **急停锁存**：任何 critical 条件 → 锁存；只能通过 `reset(token)` 显式解除（需要操作员确认令牌）；
- **安全扭矩关断（STO）接口**：锁存时调用 `sto()` 回调（真机上拉低驱动器使能线；仿真里是空操作）。

`step(now)` 由固定频率的循环调用（`run_forever`）；所有输入通过 `on_*` 方法注入，便于在测试中用假时间驱动。
进程间通信（心跳 / 指令）由部署时选择的传输层（UDS / 共享内存 / 串口）调用这些方法，本模块不绑定传输。
"""

from __future__ import annotations

import hmac
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_safety.proximity import ProximityConfig, speed_scale


@dataclass(frozen=True)
class SupervisorConfig:
    rate_hz: float = 100.0
    heartbeat_timeout_s: float = 0.25
    command_timeout_s: float = 0.5
    joint_lower_rad: Mapping[str, Sequence[float]] = field(default_factory=dict)
    joint_upper_rad: Mapping[str, Sequence[float]] = field(default_factory=dict)
    joint_max_step_rad: Mapping[str, Sequence[float]] = field(default_factory=dict)
    base_max_linear_m_s: float = 0.3
    base_max_angular_rad_s: float = 1.0
    proximity: ProximityConfig = field(default_factory=ProximityConfig)
    lidar_timeout_s: float = 0.5  # 激光多久没更新视为失效（失效时底盘按最保守倍率）


@dataclass
class SupervisorState:
    latched: bool = False
    reasons: tuple[str, ...] = ()
    last_heartbeat_s: float = -math.inf
    last_seq: int = -1
    base_scale: float = 1.0
    nearest_m: float = math.inf
    rejected_commands: int = 0
    sto_calls: int = 0


class SafetySupervisor:
    def __init__(
        self,
        config: SupervisorConfig,
        sto: Callable[[], None] | None = None,
        hold: Callable[[], None] | None = None,
        reset_token: str = "",
    ) -> None:
        self.cfg = config
        self.state = SupervisorState()
        self._sto = sto
        self._hold = hold
        self._token = reset_token
        self._last_q: dict[str, np.ndarray] = {}
        self._lidar_s = -math.inf
        self._lock = threading.Lock()
        self._stop = threading.Event()

    # ---------------------------------------------------------------- 输入

    def on_heartbeat(self, seq: int, now_s: float) -> None:
        with self._lock:
            if seq <= self.state.last_seq:
                return  # 重复 / 乱序心跳不算（防止上层卡在循环里重放旧心跳）
            self.state.last_seq = seq
            self.state.last_heartbeat_s = now_s

    def on_lidar(
        self, angles: np.ndarray, ranges: np.ndarray, heading_rad: float | None, now_s: float
    ) -> None:
        s, d = speed_scale(angles, ranges, heading_rad, self.cfg.proximity)
        with self._lock:
            self.state.base_scale, self.state.nearest_m = s, d
            self._lidar_s = now_s

    def on_joint_state(self, arm: str, q: Sequence[float]) -> None:
        with self._lock:
            self._last_q[arm] = np.asarray(q, float)

    # ---------------------------------------------------------------- 指令复核

    def check_joint_command(self, arm: str, q_cmd: Sequence[float]) -> tuple[bool, str]:
        """复核关节指令：锁存 / 越限 / 单步过大 → 拒绝。返回（是否放行, 原因）。"""
        q = np.asarray(q_cmd, float)
        with self._lock:
            if self.state.latched:
                return False, "latched"
            lo, hi = self.cfg.joint_lower_rad.get(arm), self.cfg.joint_upper_rad.get(arm)
            if lo is not None and np.any(q < np.asarray(lo) - 1e-9):
                self.state.rejected_commands += 1
                return False, "joint_lower"
            if hi is not None and np.any(q > np.asarray(hi) + 1e-9):
                self.state.rejected_commands += 1
                return False, "joint_upper"
            step = self.cfg.joint_max_step_rad.get(arm)
            last = self._last_q.get(arm)
            if (
                step is not None
                and last is not None
                and np.any(np.abs(q - last) > np.asarray(step) + 1e-9)
            ):
                self.state.rejected_commands += 1
                return False, "joint_step"
        return True, ""

    def limit_base(
        self, vx: float, vy: float, wz: float, now_s: float
    ) -> tuple[float, float, float]:
        """复核底盘速度：锁存 → 0；超限 → 裁剪；再乘人员接近倍率（激光失效时按最保守倍率）。"""
        with self._lock:
            if self.state.latched:
                return 0.0, 0.0, 0.0
            scale = self.state.base_scale
            if now_s - self._lidar_s > self.cfg.lidar_timeout_s:
                scale = min(scale, self.cfg.proximity.min_scale)
        lin = math.hypot(vx, vy)
        vmax = self.cfg.base_max_linear_m_s * scale
        if lin > vmax:
            k = vmax / lin if lin > 0 else 0.0
            vx, vy = vx * k, vy * k
        wmax = self.cfg.base_max_angular_rad_s * max(scale, 0.0)
        wz = max(-wmax, min(wmax, wz))
        return vx, vy, wz

    # ---------------------------------------------------------------- 周期

    def trip(self, reason: str) -> None:
        with self._lock:
            first = not self.state.latched
            self.state.latched = True
            if reason not in self.state.reasons:
                self.state.reasons = (*self.state.reasons, reason)
        if first:
            if self._hold is not None:
                try:
                    self._hold()
                except Exception:
                    pass
            if self._sto is not None:
                self.state.sto_calls += 1
                self._sto()

    def step(self, now_s: float) -> None:
        with self._lock:
            hb_age = now_s - self.state.last_heartbeat_s
            latched = self.state.latched
        if not latched and hb_age > self.cfg.heartbeat_timeout_s:
            self.trip("heartbeat_lost")

    def reset(self, token: str, now_s: float) -> bool:
        """解除锁存：令牌正确、且最近有心跳（上层确实恢复了）。"""
        if self._token and not hmac.compare_digest(token.encode(), self._token.encode()):
            return False
        with self._lock:
            if now_s - self.state.last_heartbeat_s > self.cfg.heartbeat_timeout_s:
                return False
            self.state.latched = False
            self.state.reasons = ()
        return True

    def run_forever(self, clock: Callable[[], float] = time.monotonic) -> None:
        period = 1.0 / self.cfg.rate_hz
        nxt = clock()
        while not self._stop.is_set():
            self.step(clock())
            nxt += period
            time.sleep(max(0.0, nxt - clock()))

    def stop(self) -> None:
        self._stop.set()
