"""时间最优路径参数化（产业级清单 1.1，TOPP-RA 思想的离散实现）。

给一条关节空间路径 q(s)（s ∈ [0, 1]，离散为 N 个点），在每个关节的速度 / 加速度上限内求最快的速度剖面：

    ṡ² 记作 x。约束：|q'(s) ṡ| ≤ v_max  →  x ≤ (v_max / |q'|)²
                     |q'(s) s̈ + q''(s) ṡ²| ≤ a_max   （s̈ = dx/ds / 2）
    前向扫描：从起点 x=0 以最大可行加速推进；后向扫描：从终点 x=0 以最大可行减速回推；取两者较小值。

然后按 dt 重采样成等时间间隔的轨迹。与 MoveIt 的 TOTG / TOPP-RA 结果一致性好，且纯 numpy、O(N·dof)。
可选 `jerk_smooth`：对速度剖面做一次滑动平均（近似 jerk 限制，Ruckig 式严格 jerk 限制见 `otg`）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emb_core.types import MatrixLike, VectorLike


@dataclass
class ToppResult:
    t: np.ndarray  # (M,) 时间戳
    q: np.ndarray  # (M, dof)
    qd: np.ndarray  # (M, dof)
    qdd: np.ndarray  # (M, dof)
    duration_s: float
    s_dot: np.ndarray  # 离散路径上的速度剖面 (N,)


def _derivs(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(Q)
    s = np.linspace(0.0, 1.0, N)
    d1 = np.gradient(Q, s, axis=0)
    d2 = np.gradient(d1, s, axis=0)
    return s, d1, d2


def _accel_bounds(
    d1: np.ndarray, d2: np.ndarray, x: float, a_max: np.ndarray
) -> tuple[float, float]:
    """给定 x = ṡ²，s̈ 的可行区间 [lo, hi]（逐关节求交）。"""
    lo, hi = -np.inf, np.inf
    for j in range(len(a_max)):
        a, b = d1[j], d2[j] * x
        if abs(a) < 1e-12:
            if abs(b) > a_max[j] + 1e-9:
                return 1.0, -1.0  # 不可行
            continue
        r1, r2 = (-a_max[j] - b) / a, (a_max[j] - b) / a
        lo, hi = max(lo, min(r1, r2)), min(hi, max(r1, r2))
    return lo, hi


def parameterize(
    path: MatrixLike,
    v_max: VectorLike,
    a_max: VectorLike,
    dt: float = 1 / 30,
    jerk_smooth: int = 0,
) -> ToppResult:
    Q = np.asarray(path, float)
    if len(Q) < 2:
        raise ValueError("路径至少 2 个点")
    # 按弧长（关节空间欧氏长度）重采样到均匀间隔：输入点间距不均匀时（例如钳制 B 样条的等参数采样，
    # 端点附近点很密），等参数 s 下 q'(s) 剧烈变化，数值 q'' 很大，加速度约束会把速度压得过低
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-12])
    arc, Q = arc[keep], Q[keep]
    if len(Q) < 2 or arc[-1] <= 0:
        raise ValueError("路径长度为零")
    n = max(200, len(Q))
    s1 = np.linspace(0.0, arc[-1], n)
    Q = np.column_stack([np.interp(s1, arc, Q[:, j]) for j in range(Q.shape[1])])
    vm, am = np.asarray(v_max, float), np.asarray(a_max, float)
    s, d1, d2 = _derivs(Q)
    N = len(s)
    ds = s[1] - s[0]
    x_vel = np.array([np.min((vm / np.maximum(np.abs(d1[i]), 1e-12)) ** 2) for i in range(N)])
    # 加速度约束也限制 x：|q''| x ≤ a_max 在 s̈ = 0 时必须可行
    x_acc = np.array([np.min(am / np.maximum(np.abs(d2[i]), 1e-12)) for i in range(N)])
    x_max = np.minimum(x_vel, x_acc)

    # 可达集扫描（TOPP-RA 的做法）：每一步的 s̈ 界要在区间**两端**都成立，否则离散化后在区间末端超限。
    # 前向：x_{i+1} = x_i + 2 u ds，u 必须同时满足 i 处（x_i）与 i+1 处（x_{i+1}）的加速度约束 → 二分收紧。
    def feasible(i: int, x: float, u: float) -> bool:
        lo, hi = _accel_bounds(d1[i], d2[i], x, am)
        return lo - 1e-9 <= u <= hi + 1e-9

    fwd = np.zeros(N)
    for i in range(N - 1):
        lo, hi = _accel_bounds(d1[i], d2[i], fwd[i], am)
        u = max(hi, 0.0) if hi >= lo else 0.0
        nxt = min(x_max[i + 1], max(0.0, fwd[i] + 2 * u * ds))
        for _ in range(30):  # 收紧直到 i+1 处也可行
            uu = (nxt - fwd[i]) / (2 * ds)
            if feasible(i + 1, nxt, uu) or nxt <= fwd[i]:
                break
            nxt = fwd[i] + 0.7 * (nxt - fwd[i])
        fwd[i + 1] = nxt
    bwd = np.zeros(N)
    for i in range(N - 1, 0, -1):
        lo, hi = _accel_bounds(d1[i], d2[i], bwd[i], am)
        u = min(lo, 0.0) if hi >= lo else 0.0
        prv = min(x_max[i - 1], max(0.0, bwd[i] - 2 * u * ds))
        for _ in range(30):  # 收紧直到 i−1 处也可行（该段的减速度 = (x_i − x_{i−1}) / 2ds）
            uu = (bwd[i] - prv) / (2 * ds)
            if feasible(i - 1, prv, uu) or prv <= bwd[i]:
                break
            prv = bwd[i] + 0.7 * (prv - bwd[i])
        bwd[i - 1] = prv
    x = np.minimum(fwd, bwd)
    x[0] = x[-1] = 0.0
    sd = np.sqrt(np.maximum(x, 0.0))
    if jerk_smooth > 1:
        k = np.ones(jerk_smooth) / jerk_smooth
        sd_s = np.convolve(sd, k, mode="same")
        sd = np.minimum(sd, sd_s)  # 只允许变慢（仍满足约束）
        sd[0] = sd[-1] = 0.0
    # 时间：dt_i = 2 ds / (ṡ_i + ṡ_{i+1})（梯形积分）
    avg = (sd[:-1] + sd[1:]) / 2
    avg = np.where(avg < 1e-9, np.nan, avg)
    dti = ds / avg
    # 端点速度为 0 的段用匀加速公式 dt = 2 ds / ṡ_next
    for i in np.nonzero(~np.isfinite(dti))[0]:
        v = max(sd[i], sd[i + 1], 1e-6)
        dti[i] = 2 * ds / v
    t_nodes = np.concatenate([[0.0], np.cumsum(dti)])
    T = float(t_nodes[-1])
    tt = np.arange(0.0, T + 1e-9, dt)
    if tt[-1] < T:
        tt = np.append(tt, T)
    # 每段内 s̈ 恒定（x 对 s 线性 ⇔ 匀加速）：s(t) = s_i + ṡ_i τ + ½ s̈_i τ²。
    # 用它插值而不是对 s(t) 线性插值——线性插值让 ṡ 在节点处阶跃，数值 q̈ 出现尖峰（伪加速度超限）
    k = np.clip(np.searchsorted(t_nodes, tt, side="right") - 1, 0, N - 2)
    tau = tt - t_nodes[k]
    sdd = (x[k + 1] - x[k]) / (2 * ds)
    sq = np.clip(s[k] + sd[k] * tau + 0.5 * sdd * tau**2, s[k], s[k + 1])
    q = np.column_stack([np.interp(sq, s, Q[:, j]) for j in range(Q.shape[1])])
    qd = np.gradient(q, tt, axis=0) if len(tt) > 1 else np.zeros_like(q)
    qdd = np.gradient(qd, tt, axis=0) if len(tt) > 1 else np.zeros_like(q)
    return ToppResult(tt, q, qd, qdd, T, sd)
