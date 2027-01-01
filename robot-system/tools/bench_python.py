#!/usr/bin/env python3
"""Python 侧热点基准：与 `make cpp-bench` 同一组场景，用于"Python 推理 vs C++ 运行时"对比（方案 8.0.13）。

用法：python3 tools/bench_python.py [迭代次数]
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

import numpy as np

from emb_core.types import ActionChunk, JointCommand, JointState
from emb_policies.executor import ChunkExecutor
from emb_safety.chain import SafetyChain
from emb_safety.filters import EffortGuard, JointLimitFilter, VelocityLimitFilter


def bench(name: str, iters: int, fn: Callable[[int], object]) -> None:
    for i in range(iters // 10 + 1):
        fn(i)
    us = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter()
        fn(i)
        us[i] = (time.perf_counter() - t0) * 1e6
    p50, p95, p99 = np.percentile(us, [50, 95, 99])
    print(
        f"{name:<28} n={iters:<7d} p50={p50:8.3f}  p95={p95:8.3f}  p99={p99:8.3f}  max={us.max():8.3f} us"
    )


def main() -> int:
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    chain = SafetyChain(
        [
            JointLimitFilter([-2.0] * 6, [2.0] * 6, 0.1),
            VelocityLimitFilter([1.0] * 6, 1 / 30),
            EffortGuard([5.0] * 6),
        ]
    )
    names = tuple(f"j{i}" for i in range(6))
    state = JointState(names, np.zeros(6), effort_nm=np.full(6, 0.1))
    cmd = JointCommand(position_rad=[0.1, 0.2, 0.3, 0.4, 0.5, 3.0])
    bench("safety_chain.filter (6)", iters, lambda _: chain.filter(cmd, state))

    H, D = 50, 14
    data = np.sin(np.arange(H * D, dtype=np.float64)).reshape(H, D)
    dn = tuple(f"d{i}" for i in range(D))
    latest = ChunkExecutor("latest")
    latest.push(ActionChunk(0.0, 0.02, data, dn))
    bench("executor.latest (50x14)", iters, lambda i: latest.action_at(0.0005 * i))
    ens = ChunkExecutor("ensemble", 0.01, 8)
    for k in range(8):
        ens.push(ActionChunk(0.02 * k, 0.02, data, dn))
    bench("executor.ensemble (8x50x14)", iters, lambda i: ens.action_at(0.15 + 0.00001 * i))
    return 0


if __name__ == "__main__":
    sys.exit(main())
