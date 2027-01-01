#!/usr/bin/env python3
"""轨迹评测演示：同一条真值轨迹，模拟三种典型 SLAM 误差，看 ATE / RPE 和对齐方式的影响。

1. 白噪声（视觉跟踪抖动）
2. 累积漂移（VIO 长时间漂移）
3. 尺度错误（单目 SLAM，没有绝对尺度）→ SE(3) 对齐误差大，Sim(3) 对齐后接近 0
"""

from __future__ import annotations

import math

import _path
import numpy as np

from emb_core.geometry import rpy_to_matrix
from emb_mapping import Trajectory, evaluate, write_tum


def square_loop(n: int = 400) -> Trajectory:
    """边长 2 m 的方形回环（室内手持采集的典型轨迹）。"""
    t = np.linspace(0, 40, n)
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    for i, s in enumerate(np.linspace(0, 4, n)):
        seg, u = int(min(s, 3.999)), s - int(min(s, 3.999))
        corners = [(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)]
        (x0, y0), (x1, y1) = corners[seg], corners[seg + 1]
        poses[i, :3, 3] = [x0 + u * (x1 - x0), y0 + u * (y1 - y0), 1.2 + 0.05 * math.sin(s * 3)]
        poses[i, :3, :3] = rpy_to_matrix(0.0, 0.0, seg * math.pi / 2)
    return Trajectory(t, poses)


def main() -> int:
    rng = np.random.default_rng(0)
    gt = square_loop()
    cases = {}
    noisy = gt.poses.copy()
    noisy[:, :3, 3] += rng.normal(0, 0.01, (len(gt), 3))
    cases["白噪声 1 cm"] = Trajectory(gt.stamps_s, noisy)
    drift = gt.poses.copy()
    drift[:, :3, 3] += np.linspace(0, 1, len(gt))[:, None] * np.array([0.15, -0.1, 0.02])
    cases["累积漂移 18 cm"] = Trajectory(gt.stamps_s, drift)
    cases["尺度 ×0.6（单目）"] = gt.transformed(np.eye(4), scale=0.6)

    print(f"真值轨迹：{len(gt)} 帧，长度 {gt.path_length_m():.2f} m\n")
    print(f"{'情形':<18}{'对齐':<6}{'ATE rmse':>10}{'RPE rmse':>10}{'尺度':>8}")
    for name, est in cases.items():
        for mode in ("se3", "sim3"):
            m = evaluate(gt, est, align_mode=mode, rpe_delta=10)
            print(
                f"{name:<18}{mode:<6}{m.ate_m.rmse:>9.3f}m{m.rpe_trans_m.rmse:>9.3f}m{m.scale:>8.3f}"
            )
    write_tum(_path.OUT / "square_gt.txt", gt)
    write_tum(_path.OUT / "square_drift.txt", cases["累积漂移 18 cm"])
    print(f"\nTUM 文件已写到 {_path.OUT}，可用 `emb slam-eval --gt ... --est ...` 或 evo 交叉验证")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
