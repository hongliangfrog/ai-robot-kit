"""在线轨迹生成（产业级清单 1.1；加固第 1 轮重写，对标 Ruckig 的约束语义）。

每个控制周期给新目标，输出严格满足**速度 / 加速度 / 加加速度**上限的下一步状态。适合遥操作、视觉伺服、导纳控制这类
"目标一直在变"的场景：目标突变时机器人不会猛地一跳。

每个关节独立（sync = True 时按最慢关节缩放其他关节的限值，近似同时到达）：
1. 期望速度 v* = sign(Δ) · min(v_max, v_stop(|Δ|))，其中 v_stop 是在 a_max、j_max 下还能在剩余距离内停住的最大速度
   （加加速度受限的制动距离：d(v) = v·(v/a + a/j)/2 的反函数，保守取值）；
2. 期望加速度 a* = clip((v* − v)/τ, ±a_max)，τ 取 max(dt, a_max/j_max)——速度环时间常数不小于"加速度从 0 升到满"的时间，
   否则每步都在 ±a_max 之间切换；
3. 加加速度限制：a ← a + clip(a* − a, ±j_max·dt)；
4. 积分：v ← clip(v + a·dt, ±v_max)（被速度限幅时加速度同步置为实际值，保证 |Δv| ≤ a_max·dt）；
   q ← q + (v_old + v)/2·dt；
5. 到达：|Δ| 足够小且速度足够小 → 落到目标（落点跳变 ≤ settle_eps，速度跳变 ≤ a_max·dt）。

不变量（每步都成立，测试逐步检查）：|v| ≤ v_max，|Δv| ≤ a_max·dt，|Δa| ≤ j_max·dt。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


def _stop_speed(d: float, a: float, j: float) -> float:
    """剩余距离 d 内（加速度 a、加加速度 j 受限）能停下的最大速度。

    制动距离近似 d(v) = v²/(2a) + v·a/(2j)（先把减速度从 0 升到 a 的额外距离），对 v 求正根。"""
    if d <= 0:
        return 0.0
    b = a / (2 * j) if j > 0 else 0.0
    c2 = 1.0 / (2 * a)
    # c2 v² + b v − d = 0
    return (-b + math.sqrt(b * b + 4 * c2 * d)) / (2 * c2)


@dataclass
class OnlineTrajectory:
    v_max: np.ndarray
    a_max: np.ndarray
    j_max: np.ndarray
    q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    v: np.ndarray = field(default_factory=lambda: np.zeros(0))
    a: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sync: bool = True
    settle_eps: float = 1e-4

    @staticmethod
    def create(
        q0: Sequence[float],
        v_max: Sequence[float],
        a_max: Sequence[float],
        j_max: Sequence[float],
        sync: bool = True,
    ) -> OnlineTrajectory:
        n = len(q0)
        vm, am, jm = (np.asarray(x, float) for x in (v_max, a_max, j_max))
        if np.any(vm <= 0) or np.any(am <= 0) or np.any(jm <= 0):
            raise ValueError("v_max / a_max / j_max 必须为正")
        return OnlineTrajectory(
            vm, am, jm, np.asarray(q0, float).copy(), np.zeros(n), np.zeros(n), sync
        )

    def _limits(self, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.sync:
            return self.v_max, self.a_max, self.j_max
        # 估计每个关节单独完成的时间（梯形近似），按最慢的缩放其他关节（缩放只会收紧，约束仍满足）
        t = np.array(
            [
                abs(d) / vm + vm / am if abs(d) > 1e-9 else 0.0
                for d, vm, am in zip(dq, self.v_max, self.a_max)
            ]
        )
        T = float(t.max())
        if T <= 1e-9:
            return self.v_max, self.a_max, self.j_max
        k = np.clip(np.where(t > 1e-9, t / T, 1.0), 1e-3, 1.0)
        return self.v_max * k, self.a_max * k, self.j_max * k

    def step(self, target: Sequence[float], dt: float) -> np.ndarray:
        if dt <= 0:
            raise ValueError("dt 必须为正")
        tgt = np.asarray(target, float)
        dq = tgt - self.q
        vm, am, jm = self._limits(dq)
        # 同步缩放只用于"规划期望"，不能让当前已有的速度 / 加速度因为限值突然变小而被瞬间截断：
        # 实际的变化率限制始终用原始限值（硬件真实能力），期望值用缩放后的限值
        for i in range(len(self.q)):
            d = float(dq[i])
            v0, a0 = float(self.v[i]), float(self.a[i])
            A, J, V = float(self.a_max[i]), float(self.j_max[i]), float(self.v_max[i])
            if abs(d) < self.settle_eps and abs(v0) <= A * dt and abs(a0) <= J * dt:
                self.q[i], self.v[i], self.a[i] = tgt[i], 0.0, 0.0
                continue
            v_star = math.copysign(
                min(float(vm[i]), _stop_speed(abs(d), float(am[i]), float(jm[i]))), d
            )
            tau = max(dt, A / J)
            a_star = max(-float(am[i]), min(float(am[i]), (v_star - v0) / tau))
            a1 = a0 + max(-J * dt, min(J * dt, a_star - a0))
            a1 = max(-A, min(A, a1))
            v1 = v0 + a1 * dt
            if abs(v1) > V:
                v1 = math.copysign(V, v1)
                a1 = (v1 - v0) / dt  # 实际加速度（|·| ≤ A，因为 |v0| ≤ V）
                a1 = max(a0 - J * dt, min(a0 + J * dt, a1))
                v1 = v0 + a1 * dt
            q1 = self.q[i] + (v0 + v1) / 2 * dt
            # 越过目标：夹到目标，速度按加速度限制减小（不直接清零，避免速度跳变）
            if (tgt[i] - q1) * d < 0:
                q1 = tgt[i]
                dv = max(-A * dt, min(A * dt, -v0))
                v1 = v0 + dv
                a1 = max(a0 - J * dt, min(a0 + J * dt, dv / dt))
            self.q[i], self.v[i], self.a[i] = q1, v1, a1
        return self.q.copy()

    def done(self, target: Sequence[float], tol: float = 1e-3) -> bool:
        return bool(
            np.all(np.abs(np.asarray(target) - self.q) < tol) and np.all(np.abs(self.v) < 1e-2)
        )
