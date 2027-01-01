"""MPPI 模型预测路径积分控制（控制导航待办 C4；精化 R2，对标 Nav2 MPPI Controller / Williams 2017）。

每个控制周期：
1. 采样：K 条控制序列 (K × T × 3)。其中 (1 − explore_ratio) 围绕上一周期的最优解（左移一步热启动）加高斯噪声，
   explore_ratio 围绕零速加噪声（跳出局部极小，例如正前方的障碍）；第 0 条保留无噪声的热启动解；
2. 约束：速度上下限 + **加速度约束**（每个时间步的速度变化 ≤ accel_max·dt，首步相对上一周期实际下发的指令）；
3. 批量前向仿真（向量化 numpy，中点积分）；
4. 代价（每条轨迹）：
   - 路径跟随：轨迹点到路径**线段**的精确距离（均值）；
   - 路径进度：终点在路径上的**弧长投影**，越远越好；
   - 目标：接近路径终点时的终点距离；
   - 朝向：与匹配线段切向的偏差；
   - 障碍：代价地图均值 + 碰到 LETHAL 的大惩罚；
   - 平滑：相邻控制差分；
   - 控制代价（信息论项）：γ · Σ uᵀΣ⁻¹ε（Williams 2017 式 (29)）；
5. 权重 w_k = exp(−(S_k − min S)/λ)；λ 按**有效样本数** ESS = 1/Σw² 自适应（ESS/K 偏离 ess_target 时指数调整，限幅）；
6. 加权平均 → Savitzky-Golay（5 点二次）平滑 → 再次施加约束；平均解碰撞则退回最优单条。

全部轨迹碰撞 → 返回 None（交给纯追踪 / 恢复行为）。`last_info` 给出诊断：ESS、λ、最小代价、碰撞样本比例。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

LETHAL = 253

VecCost = Callable[[np.ndarray, np.ndarray], np.ndarray]

_SG5 = np.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0  # Savitzky-Golay 5 点二次平滑系数


@dataclass(frozen=True)
class MppiConfig:
    horizon: int = 25
    dt: float = 0.1
    samples: int = 400
    temperature: float = 0.3  # λ 初值
    noise_std: tuple[float, float, float] = (0.15, 0.1, 0.4)
    v_max: tuple[float, float, float] = (0.35, 0.25, 1.2)
    v_min: tuple[float, float, float] = (-0.1, -0.25, -1.2)
    accel_max: tuple[float, float, float] = (1.0, 1.0, 3.0)
    holonomic: bool = True
    explore_ratio: float = 0.1
    noise_correlation: float = 0.8  # 采样噪声的时间相关系数（0 = 独立同分布）
    gamma: float = 0.015  # 控制代价权重
    ess_target: float = 0.1  # 目标有效样本比例（0 = 不自适应）
    lambda_min: float = 0.02
    lambda_max: float = 5.0
    w_path: float = 5.0
    w_progress: float = 3.0
    w_goal: float = 5.0
    w_obstacle: float = 0.05
    collision_cost: float = 1e4
    w_smooth: float = 0.5
    w_heading: float = 0.5
    path_window_factor: float = 2.0  # 只看前方 factor × (v_max · T · dt) 的路径
    blocked_path_scale: float = 0.1  # 局部路径穿过 LETHAL 时路径跟随项的权重倍率
    seed: int = 0


def _densify(P: np.ndarray, step: float) -> np.ndarray:
    """折线按 `step` 加密（兼容旧调用；线段距离不再依赖加密）。"""
    if len(P) < 2:
        return P
    out = [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
    return np.asarray(out)


def vector_cost(cost_fn: Callable[[float, float], int]) -> VecCost:
    """标量代价函数 → 向量化（慢，仅用于没有栅格数组的代价源；有 `LayeredCostmap` 时用 `grid_cost`）。"""

    def f(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        flat = [cost_fn(float(a), float(b)) for a, b in zip(xs.ravel(), ys.ravel())]
        return np.asarray(flat, float).reshape(xs.shape)

    return f


def grid_cost(
    master: np.ndarray, origin_xy: tuple[float, float], resolution: float, outside: int = 255
) -> VecCost:
    """栅格代价数组的向量化查询（地图外 = `outside`）。"""
    h, w = master.shape

    def f(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        ix = np.floor((xs - origin_xy[0]) / resolution).astype(np.int64)
        iy = np.floor((ys - origin_xy[1]) / resolution).astype(np.int64)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        out = np.full(xs.shape, float(outside))
        out[ok] = master[iy[ok], ix[ok]]
        return out

    return f


def segment_projection(pts: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """点集 (…, 2) 到折线 P (M, 2) 的精确投影：返回 (距离, 所在线段索引, 沿折线的弧长)。"""
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = np.maximum((AB**2).sum(1), 1e-12)
    cum = np.concatenate([[0.0], np.cumsum(np.sqrt(L2))])[:-1]
    shp = pts.shape[:-1]
    Q = pts.reshape(-1, 2)
    t = np.clip(((Q[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0.0, 1.0)  # (N, S)
    proj = A[None] + t[..., None] * AB[None]
    d = np.linalg.norm(Q[:, None, :] - proj, axis=2)
    j = d.argmin(axis=1)
    n = np.arange(len(Q))
    s = cum[j] + t[n, j] * np.sqrt(L2[j])
    return d[n, j].reshape(shp), j.reshape(shp), s.reshape(shp)


@dataclass
class Mppi:
    config: MppiConfig = field(default_factory=MppiConfig)
    U: np.ndarray | None = None  # (T, 3) 当前最优控制序列
    last_best: np.ndarray | None = None  # (T, 3) 最优轨迹（诊断 / 可视化）
    last_info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.config.seed)
        self.lam = float(self.config.temperature)
        self._last_cmd: np.ndarray | None = None
        self._pose0: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        self.U = None
        self._last_cmd = None
        self.lam = float(self.config.temperature)

    # ---------------------------------------------------------------- 内部

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        c = self.config
        lo, hi = np.asarray(c.v_min, float).copy(), np.asarray(c.v_max, float).copy()
        if not c.holonomic:
            lo[1] = hi[1] = 0.0
        return lo, hi

    def _constrain(self, U: np.ndarray, u_prev: np.ndarray) -> np.ndarray:
        """速度限幅 + 加速度约束（沿时间逐步，向量化到样本维）。U: (K, T, 3) 或 (T, 3)。"""
        c = self.config
        lo, hi = self._bounds()
        single = U.ndim == 2
        X = U[None] if single else U
        X = np.clip(X, lo, hi)
        da = np.asarray(c.accel_max, float) * c.dt
        prev = np.broadcast_to(u_prev, (X.shape[0], 3)).copy()
        for t in range(X.shape[1]):
            X[:, t] = np.clip(X[:, t], prev - da, prev + da)
            prev = X[:, t]
        out: np.ndarray = X[0] if single else X
        return out

    def _rollout(self, pose: tuple[float, float, float], U: np.ndarray) -> np.ndarray:
        """U: (K, T, 3) → 轨迹 (K, T, 3)。"""
        c = self.config
        K, T, _ = U.shape
        x = np.full(K, pose[0])
        y = np.full(K, pose[1])
        th = np.full(K, pose[2])
        out = np.empty((K, T, 3))
        for t in range(T):
            vx, vy, wz = U[:, t, 0], U[:, t, 1], U[:, t, 2]
            thm = th + wz * c.dt / 2
            cs, sn = np.cos(thm), np.sin(thm)
            x = x + (cs * vx - sn * vy) * c.dt
            y = y + (sn * vx + cs * vy) * c.dt
            th = th + wz * c.dt
            out[:, t, 0], out[:, t, 1], out[:, t, 2] = x, y, th
        return out

    def _local_path(self, P: np.ndarray, pose: tuple[float, float, float]) -> np.ndarray:
        c = self.config
        reach = c.path_window_factor * float(np.max(np.abs(c.v_max[:2]))) * c.horizon * c.dt
        _, j, s0 = segment_projection(np.asarray(pose[:2], float)[None], P)
        seglen = np.linalg.norm(np.diff(P, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seglen)])
        i0 = int(j[0])
        i1 = int(np.searchsorted(cum, float(s0[0]) + reach)) + 1
        Q = P[i0 : max(i0 + 2, min(len(P), i1 + 1))]
        return Q if len(Q) >= 2 else P[-2:]

    # ---------------------------------------------------------------- 接口

    def command(
        self,
        pose: tuple[float, float, float],
        vel: tuple[float, float, float],
        path: Sequence[Sequence[float]],
        cost: VecCost | None = None,
    ) -> tuple[float, float, float] | None:
        c = self.config
        P0 = np.asarray(path, float)[:, :2]
        if len(P0) < 2:
            return None
        P = self._local_path(P0, pose)
        T, K = c.horizon, c.samples
        u_prev = self._last_cmd if self._last_cmd is not None else np.asarray(vel, float)
        if self.U is None:
            self.U = np.tile(u_prev, (T, 1))
        else:
            self.U = np.vstack([self.U[1:], self.U[-1:]])  # 热启动：左移一步
        sigma = np.asarray(c.noise_std, float)
        w = self.rng.normal(0.0, 1.0, (K, T, 3))
        a = float(c.noise_correlation)
        if a > 0:
            # 时间相关噪声（一阶 AR，稳态方差不变）：i.i.d. 噪声几乎采不到"持续侧移 / 持续转向"的序列，
            # 障碍正前方时就绕不过去
            k = np.sqrt(1.0 - a * a)
            for t in range(1, T):
                w[:, t] = a * w[:, t - 1] + k * w[:, t]
        eps = w * sigma
        if not c.holonomic:
            eps[:, :, 1] = 0.0
        n_exp = int(round(c.explore_ratio * K))
        base = np.broadcast_to(self.U, (K, T, 3)).copy()
        if n_exp > 0:
            base[K - n_exp :] = 0.0  # 探索样本：围绕零速
        eps[0] = 0.0  # 第 0 条：无噪声热启动解
        Us = self._constrain(base + eps, u_prev)
        eps_eff = Us - self.U[None]  # 约束后的实际扰动
        traj = self._rollout(pose, Us)
        self._pose0 = pose
        S, collide = self._cost(traj, Us, P, cost)
        # 信息论控制代价 γ · Σ_t uᵀ Σ⁻¹ ε（只对热启动样本；探索样本不计，否则被系统性惩罚）
        inv = np.where(sigma > 0, 1.0 / np.maximum(sigma, 1e-9) ** 2, 0.0)
        ctrl = c.gamma * np.einsum("tc,ktc,c->k", self.U, eps_eff, inv)
        if n_exp > 0:
            ctrl[K - n_exp :] = 0.0
        S = S + ctrl
        ok = ~collide & np.isfinite(S)
        if not ok.any():
            self.last_info = {
                "ess": 0.0,
                "lambda": self.lam,
                "min_cost": float("inf"),
                "collision_ratio": 1.0,
            }
            return None
        Smin = float(S[ok].min())
        w = np.where(ok, np.exp(-(S - Smin) / max(self.lam, 1e-9)), 0.0)
        w /= w.sum()
        ess = float(1.0 / np.sum(w**2))
        if c.ess_target > 0:
            # 自适应温度：ESS 偏小 → 升温。步长 0.2（半衰）+ 限幅 ±30%/周期，避免在两个值之间来回振荡
            ratio = (ess / K) / c.ess_target
            step = float(np.clip(-0.2 * np.log(max(ratio, 1e-3)), -0.3, 0.3))
            self.lam = float(np.clip(self.lam * np.exp(step), c.lambda_min, c.lambda_max))
        U = np.einsum("k,ktc->tc", w, Us)
        if T >= 5:
            pad = np.vstack([U[:1], U[:1], U, U[-1:], U[-1:]])
            U = np.stack(
                [np.convolve(pad[:, i], _SG5[::-1], mode="valid") for i in range(3)], axis=1
            )
        U = self._constrain(U, u_prev)
        best_traj = self._rollout(pose, U[None])[0]
        if cost is not None and float(np.max(cost(best_traj[:, 0], best_traj[:, 1]))) >= LETHAL:
            k = int(np.argmin(np.where(ok, S, np.inf)))  # 加权平均解碰撞：用最优单条
            U, best_traj = Us[k].copy(), traj[k]
        self.U, self.last_best = U, best_traj
        self._last_cmd = U[0].copy()
        self.last_info = {
            "ess": round(ess, 1),
            "lambda": round(self.lam, 4),
            "min_cost": round(Smin, 3),
            "collision_ratio": round(float(collide.mean()), 3),
        }
        return float(U[0, 0]), float(U[0, 1]), float(U[0, 2])

    def _cost(
        self, traj: np.ndarray, Us: np.ndarray, P: np.ndarray, cost: VecCost | None
    ) -> tuple[np.ndarray, np.ndarray]:
        c = self.config
        K, T, _ = traj.shape
        xy = traj[:, :, :2]
        d, seg, s = segment_projection(xy, P)  # (K, T)
        total = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        # 路径被挡（Nav2 PathFollow / PathAlign 的做法）：路径上有 LETHAL 点时，跟随项降权，
        # 否则"偏离路径绕行"永远比"停在障碍前"代价高，控制器会停下不动
        w_path = c.w_path
        if cost is not None:
            dense = _densify(P, 0.05)
            if bool(np.any(cost(dense[:, 0], dense[:, 1]) >= LETHAL)):
                w_path *= c.blocked_path_scale
        S = w_path * d.mean(axis=1)
        # 进度：终点沿路径前进的距离，按"时域内最快能走的距离"归一化（与路径总长无关，
        # 否则长路径上进度项被稀释，"几乎不动"的样本总是最优）
        reach = max(float(np.max(np.abs(c.v_max[:2]))) * c.horizon * c.dt, 1e-6)
        _, _, s_start = segment_projection(np.asarray(self._pose0[:2], float)[None], P)
        S += c.w_progress * (1.0 - np.clip((s[:, -1] - float(s_start[0])) / reach, -1.0, 1.0))
        near_end = s[:, -1] >= total - 0.3
        S += c.w_goal * np.linalg.norm(xy[:, -1] - P[-1], axis=1) * near_end
        segv = np.diff(P, axis=0)
        yaw_path = np.arctan2(segv[:, 1], segv[:, 0])
        dh = np.angle(np.exp(1j * (traj[:, :, 2] - yaw_path[seg])))
        S += c.w_heading * np.abs(dh).mean(axis=1) * ~near_end  # 终点附近不强制朝向（交给目标对准）
        # 平滑：相邻控制差分的均方（按步数归一化；绝对值之和会随时域和噪声线性增长，压过其他项）
        S += c.w_smooth * (np.diff(Us, axis=1) ** 2).sum(axis=2).mean(axis=1) / max(c.dt, 1e-6)
        collide = np.zeros(K, bool)
        if cost is not None:
            cv = cost(xy[:, :, 0], xy[:, :, 1])
            S += c.w_obstacle * cv.mean(axis=1)
            collide = (cv >= LETHAL).any(axis=1)
            S += c.collision_cost * collide
        return S, collide
