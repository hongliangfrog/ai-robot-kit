"""关节轨迹跟踪控制器（控制导航待办 C7，ros2_control JointTrajectoryController 的语义）。

    ctl = JointTrajectoryController(n=5, cfg=JtcConfig(kp=[...]))
    ctl.load(times, positions)                  # 路点（相对时间，秒）
    while not ctl.done:
        cmd = ctl.update(now, q_measured)       # → 下发的位置指令（位置环舵机）/ 速度指令
        if ctl.aborted: ...

- 插值：分段三次 Hermite（路点速度由相邻差分估计，端点速度为零），位置与速度连续；
- 输出：位置模式 = 参考位置 + 前馈外的 PI 修正（补偿舵机稳态误差）；速度模式 = 参考速度 + PID(位置误差)；
- 路径容差：执行中任一关节 |误差| > `path_tolerance` → 中止（`aborted = "path_tolerance"`），输出保持当前测量位置；
- 终点容差：到达最后时刻后，|误差| ≤ `goal_tolerance` 算成功；超过 `goal_time_tolerance` 仍未到 → 中止；
- `preempt(new)`：从当前参考状态平滑衔接到新轨迹（新轨迹的第一个点被替换为当前参考位置）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.types import MatrixLike, VectorLike


@dataclass(frozen=True)
class JtcConfig:
    kp: Sequence[float] | float = 2.0
    ki: Sequence[float] | float = 0.0
    kd: Sequence[float] | float = 0.0
    i_clamp: float = 0.2
    path_tolerance: Sequence[float] | float = 0.35
    goal_tolerance: Sequence[float] | float = 0.03
    goal_time_tolerance: float = 1.0
    mode: str = "position"  # position | velocity
    max_correction: float = 0.1  # 位置模式下 PI 修正的上限（rad）
    # 精化 R6（ros2_control stopped_velocity_tolerance）：终点要求位置在容差内且速度低于它（0 = 不检查）
    stopped_velocity_tolerance: float = 0.05
    velocity_filter_s: float = 0.03  # 测量速度（差分）的一阶低通时间常数


def _vec(x: Sequence[float] | float, n: int) -> np.ndarray:
    a = np.asarray(x, float)
    return np.full(n, float(a)) if a.ndim == 0 else a.reshape(n)


@dataclass
class JointTrajectoryController:
    n: int
    cfg: JtcConfig = field(default_factory=JtcConfig)
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    q: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    v: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    t0: float | None = None
    done: bool = True
    aborted: str = ""
    succeeded: bool = False
    _i: np.ndarray | None = None
    _prev_e: np.ndarray | None = None
    _prev_now: float | None = None
    last_error: np.ndarray | None = None
    _prev_q: np.ndarray | None = None
    velocity_est: np.ndarray | None = None

    def load(
        self,
        times: VectorLike,
        positions: MatrixLike,
        velocities: MatrixLike | None = None,
    ) -> None:
        t = np.asarray(times, float)
        q = np.asarray(positions, float).reshape(len(t), self.n)
        if len(t) < 1 or np.any(np.diff(t) <= 0):
            raise ValueError("路点时间必须严格递增且至少一个点")
        if velocities is not None:
            v = np.asarray(velocities, float).reshape(len(t), self.n)
        else:
            v = np.zeros_like(q)
            for k in range(1, len(t) - 1):
                # 相邻差分平均；方向改变（局部极值）处速度置零，避免过冲
                d0 = (q[k] - q[k - 1]) / (t[k] - t[k - 1])
                d1 = (q[k + 1] - q[k]) / (t[k + 1] - t[k])
                v[k] = np.where(d0 * d1 > 0, 0.5 * (d0 + d1), 0.0)
        self.t, self.q, self.v = t, q, v
        self.t0, self.done, self.aborted, self.succeeded = None, False, "", False
        self._i, self._prev_e, self._prev_now = np.zeros(self.n), None, None
        self._prev_q, self.velocity_est = None, None

    def preempt(
        self, times: Sequence[float], positions: Sequence[Sequence[float]], now: float
    ) -> None:
        ref = self.sample(now)[0] if not self.done and self.t0 is not None else None
        pos = np.asarray(positions, float).reshape(len(times), self.n).copy()
        if ref is not None:
            pos[0] = ref
        self.load(times, pos)

    def sample(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        """参考 (位置, 速度)。"""
        if self.t0 is None:
            return self.q[0].copy(), np.zeros(self.n)
        s = now - self.t0
        t = self.t
        if s <= t[0]:
            return self.q[0].copy(), np.zeros(self.n)
        if s >= t[-1]:
            return self.q[-1].copy(), np.zeros(self.n)
        k = int(np.searchsorted(t, s) - 1)
        h = t[k + 1] - t[k]
        u = (s - t[k]) / h
        h00, h10, h01, h11 = (
            2 * u**3 - 3 * u**2 + 1,
            u**3 - 2 * u**2 + u,
            -2 * u**3 + 3 * u**2,
            u**3 - u**2,
        )
        p = h00 * self.q[k] + h10 * h * self.v[k] + h01 * self.q[k + 1] + h11 * h * self.v[k + 1]
        d00, d10, d01, d11 = (
            6 * u**2 - 6 * u,
            3 * u**2 - 4 * u + 1,
            -6 * u**2 + 6 * u,
            3 * u**2 - 2 * u,
        )
        dp = (
            d00 * self.q[k] + d10 * h * self.v[k] + d01 * self.q[k + 1] + d11 * h * self.v[k + 1]
        ) / h
        return p, dp

    def update(self, now: float, q_meas: Sequence[float]) -> np.ndarray:
        c = self.cfg
        qm = np.asarray(q_meas, float).reshape(self.n)
        if self.done:
            return qm.copy() if c.mode == "position" else np.zeros(self.n)
        if self.t0 is None:
            self.t0 = now - float(self.t[0])
        ref, vref = self.sample(now)
        e = ref - qm
        self.last_error = e
        dt = 0.0 if self._prev_now is None else max(0.0, now - self._prev_now)
        self._prev_now = now
        # 测量速度：相邻测量差分 + 一阶低通
        if self._prev_q is not None and dt > 0:
            raw = (qm - self._prev_q) / dt
            a = dt / (c.velocity_filter_s + dt) if c.velocity_filter_s > 0 else 1.0
            self.velocity_est = (
                raw
                if self.velocity_est is None
                else self.velocity_est + a * (raw - self.velocity_est)
            )
        self._prev_q = qm.copy()
        end = self.t0 + float(self.t[-1])
        if now < end and np.any(np.abs(e) > _vec(c.path_tolerance, self.n)):
            return self._abort("path_tolerance", qm)
        if now >= end:
            stopped = c.stopped_velocity_tolerance <= 0 or (
                self.velocity_est is not None
                and bool(np.all(np.abs(self.velocity_est) <= c.stopped_velocity_tolerance))
            )
            if np.all(np.abs(e) <= _vec(c.goal_tolerance, self.n)) and stopped:
                self.done, self.succeeded = True, True
                return ref if c.mode == "position" else np.zeros(self.n)
            if now - end > c.goal_time_tolerance:
                return self._abort("goal_tolerance", qm)
        kp, ki, kd = _vec(c.kp, self.n), _vec(c.ki, self.n), _vec(c.kd, self.n)
        assert self._i is not None
        if dt > 0:
            self._i = np.clip(self._i + e * dt, -c.i_clamp, c.i_clamp)
        de = np.zeros(self.n) if self._prev_e is None or dt <= 0 else (e - self._prev_e) / dt
        self._prev_e = e
        if c.mode == "velocity":
            v: np.ndarray = vref + kp * e + ki * self._i + kd * de
            return v
        corr = np.clip(ki * self._i, -c.max_correction, c.max_correction)
        out: np.ndarray = ref + corr
        return out

    def _abort(self, why: str, qm: np.ndarray) -> np.ndarray:
        self.done, self.aborted = True, why
        return qm.copy() if self.cfg.mode == "position" else np.zeros(self.n)
