#!/usr/bin/env python3
"""性能门禁（差距 §2 工程质量）：关键路径耗时基准，超出阈值即失败（CI 可用）。

    python tools/perf_gate.py            # 打印各项耗时与阈值，超标返回 1
    python tools/perf_gate.py --json

测的都是纯计算（不启动仿真、不连设备），几秒内完成：
- 意图解析 + 指代落地 + 计划编译（一条指令）
- 场景图 200 次观测融合
- 碰撞检查（双臂胶囊 × 20 个障碍）
- RRT-Connect 规划（绕开一个台面障碍）
- EKF 预测 + 更新
- 抓取候选生成 + 评分
阈值按开发机（i7-7700K）实测的约 5 倍设定，防止明显的性能回退（例如意外的 O(n²)）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np


def _timeit(fn: Callable[[], object], repeat: int) -> float:
    fn()  # 预热
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    return (time.perf_counter() - t0) / repeat * 1000.0


def bench_language() -> Callable[[], object]:
    import yaml

    from emb_task.generalist import GeneralistCompiler, Vocabulary
    from emb_task.intent import RuleIntentParser

    vocab = Vocabulary.from_dict(
        yaml.safe_load((ROOT / "configs/task/generalist.yaml").read_text(encoding="utf-8"))
    )
    comp = GeneralistCompiler(vocab, {"table": "table", "counter": "counter", "desk": "desk_work"})
    objs = [
        {
            "id": f"obj_{i}",
            "category": "cup" if i % 2 else "object",
            "color": ["red", "green", "blue"][i % 3],
            "size": "medium",
            "surface": "table" if i < 10 else "counter",
            "position": [2.0 + 0.05 * i, 8.4, 0.78],
            "confidence": 1.0,
            "description": f"东西{i}",
        }
        for i in range(20)
    ]
    p = RuleIntentParser()
    return lambda: comp.compile(p.parse("帮我把餐桌上那个绿色的杯子放到柜台上"), objs)


def bench_scene_graph() -> Callable[[], object]:
    from emb_mapping.scene_graph import SceneGraph, Surface

    rng = np.random.default_rng(0)
    pts = rng.uniform([1.5, 8.35, 0.76], [2.5, 8.95, 0.78], size=(200, 3))

    def run() -> object:
        g = SceneGraph([Surface("table", (1.45, 8.33, 2.55, 9.0), 0.751)])
        for i, p in enumerate(pts):
            g.observe("object", p, float(i), 0.6)
        return g

    return run


def _arm() -> tuple[object, object, np.ndarray, np.ndarray]:
    from emb_core.collision import ArmCollisionModel, CollisionWorld
    from emb_core.kinematics import KinematicChain

    chain = KinematicChain.from_yaml(ROOT / "configs/robot/chains/sim_so101.yaml")
    model = ArmCollisionModel(chain, radii_m=[0.03] * (chain.num_joints + 1))
    world = CollisionWorld()
    world.add_box([0.25, 0.0, -0.05], [0.15, 0.3, 0.02], "table")
    lo, hi = np.full(chain.num_joints, -2.0), np.full(chain.num_joints, 2.0)
    return model, world, lo, hi


def bench_collision() -> Callable[[], object]:
    model, world, _, _ = _arm()
    for i in range(19):
        world.add_box([0.3 + 0.02 * i, 0.2, 0.1], [0.02, 0.02, 0.02], f"o{i}")  # type: ignore[attr-defined]
    q = np.zeros(model.chain.num_joints)  # type: ignore[attr-defined]
    return lambda: world.clearance(model.capsules(q))  # type: ignore[attr-defined]


def bench_rrt() -> Callable[[], object]:
    from emb_skills.arm_planner import ArmMotionPlanner, MotionPlanConfig

    model, world, lo, hi = _arm()
    planner = ArmMotionPlanner(model, lo, hi, MotionPlanConfig(max_iterations=2000))  # type: ignore[arg-type]
    n = model.chain.num_joints  # type: ignore[attr-defined]
    a, b = np.zeros(n), np.zeros(n)
    b[0] = 1.2
    return lambda: planner.plan(a, b, world)  # type: ignore[arg-type]


def bench_ekf() -> Callable[[], object]:
    from emb_core.types import Pose2D
    from emb_mapping.state_estimator import PlanarEKF

    f = PlanarEKF()

    def run() -> object:
        f.predict(0.01, 0.0, 0.002)
        return f.update_pose(Pose2D(float(f.x[0]), float(f.x[1]), float(f.x[2])), 0.9)

    return run


def bench_grasp() -> Callable[[], object]:
    from emb_skills.grasp_planner import GraspMemory, generate, score

    mem = GraspMemory()
    return lambda: score(
        generate(np.array([0.3, 0.0, 0.8]), (0.04, 0.03, 0.08), 0.75, (0.0, 0.0)), "cup", memory=mem
    )


BENCHES: dict[str, tuple[Callable[[], Callable[[], object]], int, float]] = {
    # 名称: (构造, 重复次数, 阈值 ms)
    "language_compile": (bench_language, 50, 20.0),
    "scene_graph_200_obs": (bench_scene_graph, 5, 200.0),
    "collision_check": (bench_collision, 100, 20.0),
    "rrt_connect_plan": (bench_rrt, 3, 3000.0),
    "ekf_step": (bench_ekf, 1000, 1.0),
    "grasp_candidates": (bench_grasp, 200, 5.0),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--only", default="", help="只跑这些（逗号分隔）")
    a = ap.parse_args(argv)
    want = {x for x in a.only.split(",") if x}
    rows = []
    for name, (make, rep, limit) in BENCHES.items():
        if want and name not in want:
            continue
        ms = _timeit(make(), rep)
        rows.append({"name": name, "ms": round(ms, 3), "limit_ms": limit, "ok": ms <= limit})
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
    else:
        for r in rows:
            print(
                f"{'✓' if r['ok'] else '✗'} {r['name']:<22} {r['ms']:>9.3f} ms  （阈值 {r['limit_ms']} ms）"
            )
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
