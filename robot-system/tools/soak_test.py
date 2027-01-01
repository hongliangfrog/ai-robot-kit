#!/usr/bin/env python3
"""仿真长稳测试（产品待办 P13）：连续随机任务 + 扰动，统计成功率、MTBF、每小时干预，作为发布门禁。

    python tools/soak_test.py --hours 8 --out outputs/soak                 # 仿真时间 8 小时
    python tools/soak_test.py --hours 0.2 --out outputs/soak_smoke --seed 1  # 冒烟

每一轮：
1. 从任务池随机抽一条指令（取放、找东西、回家、收拾）；
2. 按概率注入扰动：物体偏移（`--p-shift`）、里程计漂移（`--p-drift`）、低电量（`--p-lowbat`）；
3. 执行（通用能力层），记录结果、耗时、错误码；追问时自动选第一个选项；
4. 出现异常 / 安全急停 → 记为故障（MTBF 分母），复位后继续；
5. 每 20 轮把世界复位一次（避免物体都堆到一个地方）。

输出 `summary.json`（门禁字段 `gate_passed`）与 `rounds.jsonl`；
门禁：成功率 ≥ `--min-success`、0 崩溃、MTBF ≥ `--min-mtbf-h`（仿真小时）。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))

POOL = [
    "把红色方块放到碗里",
    "把杯子放到柜台上",
    "把黄色的方块放到柜台上",
    "绿色的杯子在哪",
    "去沙发那边",
    "回家",
    "收拾一下餐桌",
    "把书桌上那个紫色的东西拿到餐桌上",
]


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--experiment", default="humanoid_general")
    ap.add_argument("--hours", type=float, default=1.0, help="仿真时间（小时）")
    ap.add_argument("--max-rounds", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-shift", type=float, default=0.3)
    ap.add_argument("--p-drift", type=float, default=0.2)
    ap.add_argument("--p-lowbat", type=float, default=0.05)
    ap.add_argument("--min-success", type=float, default=0.9)
    ap.add_argument("--min-mtbf-h", type=float, default=4.0)
    ap.add_argument(
        "--min-recovery",
        type=float,
        default=0.8,
        help="迭代 v30：每个注入场景之后下一轮（恢复轮）的最低成功率",
    )
    ap.add_argument("--out", default="outputs/soak")
    ap.add_argument(
        "--chaos",
        action="store_true",
        help="混沌模式（平台缺口 G9）：相机加噪声、机械臂状态偶发冻帧（emb_eval.fault_injection）",
    )
    ap.add_argument("--chaos-noise", type=float, default=2.0, help="相机图像噪声 σ（像素值）")
    ap.add_argument(
        "--scenario-rate",
        type=float,
        default=0.0,
        help="迭代 v9：每轮注入场景级故障（激光 / 底盘 / 定位 / 监督）的概率；0 = 不注入",
    )
    a = ap.parse_args(argv)

    import numpy as np

    from emb_apps.assembly import AssemblyOptions, assemble
    from emb_apps.build import build_session
    from emb_apps.explain import explain
    from emb_apps.generalist import reset_generalist
    from emb_apps.humanoid import reset_agent
    from emb_core.config import load_experiment, load_nav

    rng = random.Random(a.seed)
    root = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=root)
    nav_cfg = load_nav(root, cfg["nav"])
    session = build_session(cfg, root, with_policy=False)
    session.robot.connect()
    if a.chaos:
        from types import MappingProxyType

        from emb_eval.fault_injection import Fault, FaultPlan, FaultyDevice

        robot = session.robot
        frng = np.random.default_rng(a.seed)
        sim_now = session.clock.now_s
        # 时间按仿真时钟；不注入 delay（会阻塞墙钟）。相机：噪声；机械臂：每 600 s 冻帧 0.5 s 的概率性卡死
        if hasattr(robot, "_cameras"):
            robot._cameras = MappingProxyType(
                {
                    k: FaultyDevice(
                        v, FaultPlan([Fault("noise", value=a.chaos_noise)]), frng, clock=sim_now
                    )
                    for k, v in robot._cameras.items()
                }
            )
        if hasattr(robot, "_arms"):
            robot._arms = MappingProxyType(
                {
                    k: FaultyDevice(
                        v,
                        FaultPlan(
                            [Fault("stuck", after_s=600.0, duration_s=0.5, methods=("read_state",))]
                        ),
                        frng,
                        clock=sim_now,
                    )
                    for k, v in robot._arms.items()
                }
            )
        print("混沌模式：相机噪声 + 机械臂状态冻帧", flush=True)
    asm = assemble(
        session, cfg, nav_cfg, root, profile="soak", options=AssemblyOptions(generalist=True)
    )
    agent, g = asm.agent, asm.generalist
    print("装配清单：\n" + asm.render_manifest(), flush=True)
    home = agent.places["home"]
    scene = session.extras.get("scene")
    raw_base = getattr(session.robot.base, "inner", None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rounds_f = (out / "rounds.jsonl").open("w", encoding="utf-8")
    clock = session.clock
    t_sim0 = clock.now_s()
    t_wall0 = time.perf_counter()
    ok = n = faults = crashes = interventions = 0
    codes: dict[str, int] = {}
    # 迭代 v9：场景级故障（每轮按概率注入一个，轮末清除）
    from emb_eval.fault_scenarios import all_scenarios

    scenarios = all_scenarios() if a.scenario_rate > 0 else []
    sc_stats: dict[str, dict[str, int]] = {}
    recovering: str | None = None  # 迭代 v30：上一轮注入的场景名（本轮是它的恢复轮）
    n_injected = 0

    def reset_world(seed: int) -> None:
        reset_agent(agent, home, seed=seed)
        asm.reset_pose(home)  # 融合定位不沿用上一轮（尤其是 pose_jump 之后）
        reset_generalist(g)
        for sid in list(g.world.surfaces)[:3]:
            g.look_at(sid)
        agent.navigate("home")

    try:
        reset_world(a.seed)
        while (clock.now_s() - t_sim0) / 3600 < a.hours and n < a.max_rounds:
            if n and n % 20 == 0:
                reset_world(a.seed + n)
            text = rng.choice(POOL)
            pert = []
            if scene is not None and rng.random() < a.p_shift:
                names = [o for o in getattr(scene, "object_names", []) if o not in ("bowl",)]
                if names:
                    name = rng.choice(names)
                    try:
                        T = np.array(scene.object_pose(name), dtype=float)
                        T[0, 3] += rng.uniform(-0.04, 0.04)
                        T[1, 3] += rng.uniform(-0.04, 0.04)
                        T[2, 3] += 0.002  # 略抬高，避免穿进桌面
                        scene.set_object_pose(name, T)
                        pert.append(f"shift:{name}")
                    except Exception:
                        pass
            if raw_base is not None and rng.random() < a.p_drift:
                raw_base._odom_noise = 0.03
                pert.append("drift")
            if (
                agent.battery is not None
                and rng.random() < a.p_lowbat
                and hasattr(agent.battery, "set_soc")
            ):
                agent.battery.set_soc(0.15)
                pert.append("lowbat")
            t0 = clock.now_s()
            row: dict[str, object] = {"round": n, "instruction": text, "perturbations": pert}
            sc = None
            if scenarios and rng.random() < a.scenario_rate:
                sc = rng.choice(scenarios)
                try:
                    sc.inject(asm)
                    row["scenario"] = sc.name
                    sc_stats.setdefault(sc.name, {"rounds": 0, "crashes": 0})["rounds"] += 1
                except ValueError:  # 前提不满足（例如 eval profile 没有心跳）：本轮不注入
                    sc = None
            try:
                r = g.handle(text)
                guard = 0
                while r.clarification is not None and r.clarification.options and guard < 2:
                    r = g.answer(r.clarification.options[0]["value"])
                    guard += 1
                success = bool(r.success)
                row.update(
                    success=success,
                    reason=r.reason,
                    code=explain(r.reason).code if not success else "OK-000",
                )
                if any(ch.latched for ch in session.safety.values()):
                    faults += 1
                    interventions += 1
                    row["fault"] = "safety_latched"
                    for ch in session.safety.values():
                        ch.reset()
            except Exception as exc:  # 崩溃：记录后复位继续（MTBF 分母）
                crashes += 1
                faults += 1
                success = False
                row.update(
                    success=False,
                    reason=f"crash: {type(exc).__name__}: {exc}",
                    code="CRASH",
                    trace=traceback.format_exc(limit=5),
                )
                if sc is not None:
                    sc_stats[sc.name]["crashes"] += 1
                    sc.clear()
                    sc = None
                reset_world(a.seed + n + 1)
            finally:
                if raw_base is not None:
                    raw_base._odom_noise = 0.0
                if sc is not None:  # 注入的场景：本轮结束清除并复位世界（下一轮从健康状态开始）
                    sc.clear()
                    reset_world(a.seed + n + 1)
            row["sim_s"] = round(clock.now_s() - t0, 1)
            # 迭代 v30：注入轮之后的下一轮是"恢复轮"（它本身不注入）；注入轮不计入整体成功率（失败是预期的）
            injected = "scenario" in row
            if recovering is not None and not injected:
                row["recovery_of"] = recovering
                sc_stats[recovering]["recovery_rounds"] = (
                    sc_stats[recovering].get("recovery_rounds", 0) + 1
                )
                sc_stats[recovering]["recovery_ok"] = sc_stats[recovering].get(
                    "recovery_ok", 0
                ) + int(success)
            recovering = str(row["scenario"]) if injected else None
            n += 1
            if injected:
                n_injected += 1
            else:
                ok += int(success)
            c = str(row.get("code"))
            codes[c] = codes.get(c, 0) + 1
            rounds_f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            rounds_f.flush()
            if n % 10 == 0:
                print(
                    f"[{n}] 成功 {ok}/{n}，故障 {faults}，仿真 {(clock.now_s() - t_sim0) / 3600:.2f} h",
                    flush=True,
                )
    finally:
        rounds_f.close()
        session.close()
    sim_h = (clock.now_s() - t_sim0) / 3600
    mtbf = sim_h / faults if faults else math.inf
    n_clean = n - n_injected  # 迭代 v30：整体成功率只算未注入的轮次
    rate = ok / n_clean if n_clean else 0.0
    failed_sc = []
    for name, st in sc_stats.items():
        rr = st.get("recovery_rounds", 0)
        st["recovery_rate"] = round(st.get("recovery_ok", 0) / rr, 3) if rr else None
        if st["crashes"] > 0 or (rr and st["recovery_rate"] < a.min_recovery):
            failed_sc.append(name)
    summary = {
        "rounds": n,
        "successes": ok,
        "success_rate": round(rate, 4),
        "wilson_lower": round(wilson_lower(ok, n), 4),
        "faults": faults,
        "crashes": crashes,
        "interventions_per_100": round(100 * interventions / max(n, 1), 2),
        "sim_hours": round(sim_h, 3),
        "wall_s": round(time.perf_counter() - t_wall0, 1),
        "mtbf_h": None if math.isinf(mtbf) else round(mtbf, 3),
        "codes": dict(sorted(codes.items())),
        "scenarios": sc_stats,
        "scenario_rate": a.scenario_rate,
        "seed": a.seed,
        "gate": {
            "min_success": a.min_success,
            "min_mtbf_h": a.min_mtbf_h,
            "min_recovery": a.min_recovery,
            "failed_scenarios": failed_sc,
        },
        "injected_rounds": n_injected,
        "assembly_fingerprint": asm.fingerprint(),
    }
    summary["gate_passed"] = bool(
        rate >= a.min_success
        and crashes == 0
        and (math.isinf(mtbf) or mtbf >= a.min_mtbf_h)
        and not failed_sc
    )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
