"""传感器标定（SLAM 方案 S9 ~ S11）。

- `allan_deviation(x, rate)`：Allan 方差（重叠法），用于 IMU 噪声建模（角度随机游走 N、零偏不稳定性 B）；
  `allan_params` 从曲线读出 N（τ = 1 s 处，斜率 −1/2 段）与 B（曲线最低点 / 0.664）；
- `imu_static_bias(acc, gyro)`：静止采集的零偏与重力方向（加计零偏在已知水平安装时可解）；
- `camera_lidar_extrinsic(p_cam, p_lidar)`：标定板角点 / 平面中心在两个传感器坐标系下的对应点 → 刚体变换
  （Umeyama，≥ 3 组不共线），输出 T、逐点残差与 RMS；
- `odom_scale(odom_segments, ref_segments)`：轮速里程计的线速度比例与角速度比例（用激光 / 真值轨迹的分段位移作参考），
  最小二乘，返回比例与残差（轮径误差、轮距误差的直接体现）。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from emb_mapping.trajectory import umeyama


def allan_deviation(
    x: np.ndarray, rate_hz: float, n_taus: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """重叠 Allan 偏差。x：(N,) 角速度或加速度；返回 (τ 秒, σ)。"""
    y = np.asarray(x, float)
    n = len(y)
    if n < 100:
        raise ValueError("样本太少（至少 100 个，建议静止采集 ≥ 1 小时）")
    theta = np.cumsum(y) / rate_hz
    ms = np.unique(np.logspace(0, np.log10(n // 3), n_taus).astype(int))
    taus, sig = [], []
    for m in ms:
        if 2 * m >= n:
            break
        d = theta[2 * m :] - 2 * theta[m:-m] + theta[: -2 * m]
        tau = m / rate_hz
        taus.append(tau)
        sig.append(np.sqrt(np.mean(d**2) / (2 * tau * tau)))
    return np.asarray(taus), np.asarray(sig)


def allan_params(taus: np.ndarray, sigma: np.ndarray) -> dict[str, float]:
    t, s = np.asarray(taus, float), np.asarray(sigma, float)
    logt, logs = np.log10(t), np.log10(s)
    slope = np.gradient(logs, logt)
    i = int(np.argmin(np.abs(slope + 0.5)))
    # 斜率 −1/2 段：σ(τ) = N / √τ → N = σ(τ) √τ
    N = float(s[i] * np.sqrt(t[i]))
    j = int(np.argmin(s))
    B = float(s[j] / 0.664)
    return {"random_walk": N, "bias_instability": B, "bias_instability_tau_s": float(t[j])}


def imu_static_bias(
    acc: np.ndarray, gyro: np.ndarray, g: float = 9.80665
) -> dict[str, list[float] | float]:
    a = np.asarray(acc, float)
    w = np.asarray(gyro, float)
    am = a.mean(axis=0)
    up = am / np.linalg.norm(am)
    return {
        "gyro_bias": w.mean(axis=0).tolist(),
        "gyro_std": w.std(axis=0).tolist(),
        "gravity_dir": up.tolist(),
        "acc_norm_error": float(np.linalg.norm(am) - g),
        "tilt_deg": float(np.degrees(np.arccos(np.clip(abs(up[2]), -1, 1)))),
    }


def camera_lidar_extrinsic(p_cam: np.ndarray, p_lidar: np.ndarray) -> dict[str, object]:
    """返回 T_lidar_cam（把相机系点变到激光系）、逐点残差（米）、RMS。"""
    a = np.asarray(p_cam, float).reshape(-1, 3)
    b = np.asarray(p_lidar, float).reshape(-1, 3)
    if len(a) < 3 or len(a) != len(b):
        raise ValueError("至少 3 组对应点，且两边数量一致")
    if np.linalg.matrix_rank(a - a.mean(axis=0)) < 2:
        raise ValueError("对应点共线，无法唯一确定旋转（换几个标定板位置）")
    T, _ = umeyama(a, b, with_scale=False)
    res = np.linalg.norm((a @ T[:3, :3].T + T[:3, 3]) - b, axis=1)
    return {
        "T_lidar_cam": T.tolist(),
        "residuals_m": res.tolist(),
        "rms_m": float(np.sqrt(np.mean(res**2))),
    }


def odom_scale(
    odom_segments: Sequence[tuple[float, float]], ref_segments: Sequence[tuple[float, float]]
) -> dict[str, float]:
    """每段（平移距离, 转角）：里程计 vs 参考。返回线 / 角比例（参考 = 比例 × 里程计）与相对残差。"""
    o = np.asarray(odom_segments, float)
    r = np.asarray(ref_segments, float)
    if len(o) != len(r) or len(o) < 3:
        raise ValueError("至少 3 段，且两边段数一致")
    lin = float(o[:, 0] @ r[:, 0] / max(o[:, 0] @ o[:, 0], 1e-12))
    ang = float(o[:, 1] @ r[:, 1] / max(o[:, 1] @ o[:, 1], 1e-12))
    res_l = float(
        np.sqrt(np.mean((lin * o[:, 0] - r[:, 0]) ** 2)) / max(np.mean(np.abs(r[:, 0])), 1e-9)
    )
    res_a = float(
        np.sqrt(np.mean((ang * o[:, 1] - r[:, 1]) ** 2)) / max(np.mean(np.abs(r[:, 1])), 1e-9)
    )
    return {
        "linear_scale": lin,
        "angular_scale": ang,
        "linear_rel_rms": res_l,
        "angular_rel_rms": res_a,
    }
