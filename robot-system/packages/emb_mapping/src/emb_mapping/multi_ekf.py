"""多源融合 EKF（SLAM 方案 S9，参考 robot_localization）：轮速、IMU、激光 / 视觉位姿、视觉里程计统一融合。

状态 x = [x, y, yaw, vx, vy, wz, bg]（地图系位置朝向、机体系速度、陀螺零偏），匀速运动模型。

观测（全部带马氏距离门限，门限外拒绝并计数）：
- `update_wheel(vx, vy, wz)`：轮速里程计的机体速度；
- `update_gyro(wz_meas)`：陀螺（测量 = wz + bg）；
- `update_pose(pose, cov)`：激光匹配 / 视觉重定位 / 回环后的绝对位姿；
- `update_pose_partial(pose, info)`：ICP 退化时只约束非退化方向（信息矩阵形式）；

**延迟观测**：`update_*` 可带 `stamp_s`；比当前滤波时间旧的观测，回滚到保存的历史状态后重放（历史长度 `history_s`）。
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from emb_core.types import Pose2D

N = 7
X, Y, YAW, VX, VY, WZ, BG = range(N)
CHI2_GATE = {1: 10.83, 2: 13.82, 3: 16.27}  # 99.9%


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass(frozen=True)
class MultiEkfConfig:
    accel_noise: float = 0.5  # m/s²（速度随机游走）
    yaw_accel_noise: float = 1.0  # rad/s²
    bias_walk: float = 1e-4  # rad/s/√s
    history_s: float = 1.0


@dataclass
class MultiEkf:
    config: MultiEkfConfig = field(default_factory=MultiEkfConfig)
    x: np.ndarray = field(default_factory=lambda: np.zeros(N))
    P: np.ndarray = field(default_factory=lambda: np.diag([1.0, 1.0, 0.5, 0.1, 0.1, 0.1, 0.01]))
    t: float = 0.0
    rejected: dict[str, int] = field(default_factory=dict)
    _hist: deque = field(default_factory=lambda: deque(maxlen=400))  # (t, x, P, 观测回放列表)
    _replay: list = field(default_factory=list)

    def reset(self, pose: Pose2D, t: float, std_xy: float = 0.05, std_yaw: float = 0.05) -> None:
        self.x = np.zeros(N)
        self.x[[X, Y, YAW]] = [pose.x_m, pose.y_m, pose.yaw_rad]
        self.P = np.diag([std_xy**2, std_xy**2, std_yaw**2, 0.01, 0.01, 0.01, 1e-4])
        self.t = float(t)
        self._hist.clear()

    @property
    def pose(self) -> Pose2D:
        return Pose2D(float(self.x[X]), float(self.x[Y]), float(self.x[YAW]))

    def predict(self, t: float) -> None:
        dt = float(t) - self.t
        if dt <= 0:
            return
        c, s = math.cos(self.x[YAW]), math.sin(self.x[YAW])
        vx, vy, wz = self.x[VX], self.x[VY], self.x[WZ]
        self.x[X] += (c * vx - s * vy) * dt
        self.x[Y] += (s * vx + c * vy) * dt
        self.x[YAW] = _wrap(self.x[YAW] + wz * dt)
        F = np.eye(N)
        F[X, YAW] = (-s * vx - c * vy) * dt
        F[Y, YAW] = (c * vx - s * vy) * dt
        F[X, VX], F[X, VY] = c * dt, -s * dt
        F[Y, VX], F[Y, VY] = s * dt, c * dt
        F[YAW, WZ] = dt
        cf = self.config
        Q = np.zeros((N, N))
        Q[VX, VX] = Q[VY, VY] = (cf.accel_noise * dt) ** 2
        Q[WZ, WZ] = (cf.yaw_accel_noise * dt) ** 2
        Q[BG, BG] = cf.bias_walk**2 * dt
        self.P = F @ self.P @ F.T + Q
        self.t = float(t)

    def _update(
        self,
        name: str,
        z: np.ndarray,
        h: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        angle_rows: tuple[int, ...] = (),
    ) -> bool:
        y = z - h
        for r in angle_rows:
            y[r] = _wrap(float(y[r]))
        S = H @ self.P @ H.T + R
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False
        d2 = float(y @ Si @ y)
        if d2 > CHI2_GATE.get(len(z), 16.27 + 3 * (len(z) - 3)):
            self.rejected[name] = self.rejected.get(name, 0) + 1
            return False
        K = self.P @ H.T @ Si
        self.x = self.x + K @ y
        self.x[YAW] = _wrap(self.x[YAW])
        I_KH = np.eye(N) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph 形式（数值稳定）
        return True

    # ---------------------------------------------------------------- 延迟观测

    def _snapshot(self) -> None:
        self._hist.append((self.t, self.x.copy(), self.P.copy()))
        while self._hist and self.t - self._hist[0][0] > self.config.history_s:
            self._hist.popleft()

    def _at(self, stamp: float | None, fn: Callable[[], bool]) -> bool:
        if stamp is None or stamp >= self.t:
            if stamp is not None:
                self.predict(stamp)
            self._snapshot()  # 观测应用**之前**的状态：延迟观测回滚到这里
            ok = fn()
            self._replay.append((self.t, fn))
            self._replay = [r for r in self._replay if self.t - r[0] <= self.config.history_s]
            return ok
        # 延迟观测：回到 stamp 之前的最近状态 → 应用 → 重放之后的观测
        base = next((h for h in reversed(self._hist) if h[0] <= stamp), None)
        if base is None:
            return False
        now = self.t
        # 快照 base 之后（含同一时刻）应用过的观测都要重放
        later = [r for r in self._replay if r[0] >= base[0]]
        self.t, self.x, self.P = base[0], base[1].copy(), base[2].copy()
        self.predict(stamp)
        ok = fn()
        for tr, f in sorted(later, key=lambda r: r[0]):
            self.predict(tr)
            f()
        self.predict(now)
        self._replay.append((stamp, fn))
        return ok

    # ---------------------------------------------------------------- 观测

    def update_wheel(
        self,
        vx: float,
        vy: float,
        wz: float,
        std: tuple[float, float, float] = (0.05, 0.05, 0.05),
        stamp_s: float | None = None,
    ) -> bool:
        def f() -> bool:
            H = np.zeros((3, N))
            H[0, VX] = H[1, VY] = H[2, WZ] = 1.0
            return self._update(
                "wheel", np.array([vx, vy, wz]), self.x[[VX, VY, WZ]], H, np.diag(np.square(std))
            )

        return self._at(stamp_s, f)

    def update_gyro(self, wz_meas: float, std: float = 0.01, stamp_s: float | None = None) -> bool:
        def f() -> bool:
            H = np.zeros((1, N))
            H[0, WZ] = H[0, BG] = 1.0
            return self._update(
                "gyro",
                np.array([wz_meas]),
                np.array([self.x[WZ] + self.x[BG]]),
                H,
                np.array([[std**2]]),
            )

        return self._at(stamp_s, f)

    def update_pose(
        self,
        pose: Pose2D,
        cov: np.ndarray | None = None,
        stamp_s: float | None = None,
        name: str = "pose",
    ) -> bool:
        R = np.diag([0.05**2, 0.05**2, 0.03**2]) if cov is None else np.asarray(cov, float)

        def f() -> bool:
            H = np.zeros((3, N))
            H[0, X] = H[1, Y] = H[2, YAW] = 1.0
            return self._update(
                name, np.array([pose.x_m, pose.y_m, pose.yaw_rad]), self.x[[X, Y, YAW]], H, R, (2,)
            )

        return self._at(stamp_s, f)

    def update_pose_partial(
        self, pose: Pose2D, info: np.ndarray, stamp_s: float | None = None
    ) -> bool:
        """只约束信息矩阵非零的方向（ICP 退化时）：特征分解后丢掉信息 ≈ 0 的方向。"""
        ev, V = np.linalg.eigh(np.asarray(info, float))
        keep = ev > 1e-6 * max(float(ev.max()), 1e-12)
        if not keep.any():
            return False
        Vk = V[:, keep]

        def f() -> bool:
            H3 = np.zeros((3, N))
            H3[0, X] = H3[1, Y] = H3[2, YAW] = 1.0
            r = np.array([pose.x_m, pose.y_m, pose.yaw_rad]) - self.x[[X, Y, YAW]]
            r[2] = _wrap(float(r[2]))
            z = Vk.T @ r  # 投影后的残差（观测 − 预测）
            return self._update(
                "pose_partial", z, np.zeros(len(z)), Vk.T @ H3, np.diag(1.0 / ev[keep])
            )

        return self._at(stamp_s, f)
