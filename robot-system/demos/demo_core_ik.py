#!/usr/bin/env python3
"""逆运动学演示：在仿真 SO-101 链上随机取可达目标，求解并统计误差、迭代次数、成功率。"""

from __future__ import annotations

import time

import _path
import numpy as np

from emb_core.geometry import Transform
from emb_core.ik import IKOptions, solve_ik, solve_ik_multistart
from emb_core.kinematics import KinematicChain


def main() -> int:
    chain = KinematicChain.from_yaml(_path.CONFIGS / "robot" / "chains" / "sim_so101.yaml")
    lo = np.array([-2.0, -1.8, -1.6, -1.8, -2.8])
    hi = np.array([2.0, 1.8, 1.6, 1.8, 2.8])
    rng = np.random.default_rng(0)
    opt = IKOptions(position_only=True)
    ok, errs, iters, t_ms = 0, [], [], []
    n = 200
    for _ in range(n):
        q_true = rng.uniform(lo * 0.8, hi * 0.8)
        target = Transform(np.eye(3), chain.tcp_position_m(q_true))
        t0 = time.perf_counter()
        r = solve_ik_multistart(chain, target, np.zeros(5), lo, hi, opt, restarts=4)
        t_ms.append((time.perf_counter() - t0) * 1e3)
        if r.success:
            ok += 1
            errs.append(r.position_error_m * 1e3)
            iters.append(r.iterations)
    print(f"SO-101（5 个臂关节）仅位置逆运动学，{n} 个随机可达目标：")
    print(f"  成功率 {ok / n:.1%}")
    print(f"  位置误差 平均 {np.mean(errs):.4f} mm，最大 {np.max(errs):.4f} mm")
    print(f"  迭代次数 中位 {np.median(iters):.0f}，最大 {np.max(iters)}")
    print(f"  耗时 P50 {np.percentile(t_ms, 50):.2f} ms，P95 {np.percentile(t_ms, 95):.2f} ms")
    far = solve_ik(chain, Transform(np.eye(3), np.array([1.0, 0.0, 0.2])), np.zeros(5), lo, hi, opt)
    print(
        f"\n不可达目标（1 m 外）：success={far.success} reason={far.reason} 残差 {far.position_error_m:.3f} m"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
