#!/usr/bin/env python3
"""轮式人形机器人评测 v2（ADR-0021）：像素感知 + 激光定位 + 行为树恢复，在干扰条件下评测，并与 v1.1 配置对照。

    source tools/env.sh
    PY=$EMB_PY
    $PY tools/eval_humanoid_v2.py --out outputs/eval_v2                         # v2 系统，协议全部条件
    $PY tools/eval_humanoid_v2.py --ablation v1_1 --out outputs/eval_v1_1       # 同一协议下的 v1.1 配置
    $PY tools/eval_humanoid_v2.py --conditions baseline,pedestrian --trials 3   # 冒烟

输出标准评测报告（`emb_eval.report`：report.json / report.md / episodes.jsonl，带协议指纹），
可用 `emb_eval.regression` 与基线比较；另写 `details.jsonl`（每次试验的执行记录与恢复次数）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np

from emb_apps.assembly import AssemblyOptions, assemble
from emb_apps.build import build_session
from emb_apps.humanoid import reset_agent, task_success
from emb_apps.mission import MissionAgent
from emb_core.config import load_experiment, load_yaml
from emb_data.telemetry import read_events, summarize_events
from emb_eval.report import summarize, write_report
from emb_eval.runner import TrialResult


def fingerprint(proto: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(proto, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:12]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "eval" / "humanoid_v2.yaml"))
    ap.add_argument("--ablation", default=None, help="协议中的对照组名（如 v1_1）")
    ap.add_argument("--conditions", default=None, help="逗号分隔，只跑部分条件")
    ap.add_argument("--trials", type=int, default=None, help="覆盖每条件试验数")
    ap.add_argument("--out", default="outputs/eval_v2")
    a = ap.parse_args(argv)
    proto = load_yaml(Path(a.protocol))
    fp = fingerprint(proto)
    conds = [
        c for c in proto["conditions"] if not a.conditions or c["name"] in a.conditions.split(",")
    ]
    n_trials = int(a.trials or proto["trials_per_condition"])
    ab = dict((proto.get("ablations") or {}).get(a.ablation, {})) if a.ablation else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = ROOT / "configs"
    cfg = load_experiment("humanoid_living_room", config_root=configs)
    nav_cfg = load_yaml(configs / "nav" / f"{cfg['nav']}.yaml")
    nav_cfg["map"]["export"] = None
    if "perception" in ab:
        nav_cfg["perception"]["mode"] = ab["perception"]
    if "localization" in ab:
        nav_cfg["localization"]["mode"] = ab["localization"]
    linear = ab.get("executor") == "linear"
    system = a.ablation or "v2"
    rng = np.random.default_rng(int(proto.get("seed", 0)))
    results: list[TrialResult] = []
    t_start = time.perf_counter()
    with (
        build_session(cfg, configs, with_policy=False) as s,
        (out / "details.jsonl").open("w", encoding="utf-8") as fdet,
    ):
        s.robot.connect()
        asm = assemble(
            s,
            cfg,
            nav_cfg,
            configs,
            profile="eval",
            options=AssemblyOptions(telemetry=out / "telemetry.jsonl"),
        )
        agent, telemetry = asm.agent, asm.telemetry
        (out / "manifest.json").write_text(
            json.dumps(asm.manifest(), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        scene = s.extras["scene"]
        raw_base = s.robot.base.inner
        start = agent.places[proto.get("start_place", "home")]
        cx, cy = proto["cube_home_xy_m"]
        succ = proto["success"]
        order = [(c, k) for k in range(n_trials) for c in conds]
        for i, (cond, k) in enumerate(order):
            p = dict(cond.get("params") or {})
            j, sh = float(p.get("jitter_m", 0.0)), float(p.get("shift_m", 0.0))
            dx = rng.uniform(-j, j) + (rng.choice([-1, 1]) * sh if sh else 0.0)
            dy = rng.uniform(-j, j)
            seed = int(proto.get("seed", 0)) * 100000 + i
            raw_base._odom_noise = float(p.get("odom_noise", 0.0))
            raw_base._rng = np.random.default_rng(seed)
            reset_agent(
                agent,
                start,
                seed=seed,
                object_xy={"cube": (cx + dx, cy + dy)},
                soc=float(p.get("soc", 1.0)),
            )
            telemetry.emit(
                "trial",
                index=i,
                condition=cond["name"],
                seed=seed,
                cube_offset_m=[float(dx), float(dy)],
            )
            ped = p.get("pedestrian")
            if ped:
                agent.pedestrians["person1"].walk(
                    ped["route"], float(ped.get("speed_m_s", 0.6)), loop=bool(ped.get("loop", True))
                )
            # 执行中扰动：抓起后 drop_after_s 秒把方块从手里"拿走"放回地面（模拟滑落 / 被人拿走）
            drop = p.get("drop_after_s")
            drop_state = {"armed": drop is not None, "t_grasp": None, "done": False}

            def perturb(
                d: Any,
                drop_state: dict[str, Any] = drop_state,
                drop: Any = drop,
                dx: float = dx,
                dy: float = dy,
            ) -> None:  # 绑定本次试验的偏移（B023）
                if not drop_state["armed"] or drop_state["done"]:
                    return
                held = any(agent.manip.holding.values())
                if held and drop_state["t_grasp"] is None:
                    drop_state["t_grasp"] = d.time
                if drop_state["t_grasp"] is not None and d.time - drop_state["t_grasp"] >= float(
                    drop
                ):
                    # 放回餐桌原处（人把它拿回去了）。物理步钩子里直接写 qpos / qvel，不能调用会推进物理的接口
                    adr = scene._qpos_adr["cube"]
                    vadr = scene._qvel_adr["cube"]
                    d.qpos[adr : adr + 7] = [cx + dx, cy + dy, 0.766, 1.0, 0.0, 0.0, 0.0]
                    d.qvel[vadr : vadr + 6] = 0.0
                    drop_state["done"] = True

            scene.sim.pre_step.append(perturb)
            t_sim = s.clock.now_s()
            t_wall = time.perf_counter()
            mission = MissionAgent(agent, agent.battery, resume_soc=float(p.get("resume_soc", 0.9)))
            err = None
            try:
                if linear:
                    res_lin = agent.run(proto["instruction"])
                    reason = res_lin.reason
                    interrupts: list[str] = []
                else:
                    res = mission.run(proto["instruction"])
                    reason, interrupts = res.reason, res.interrupts
            except Exception as exc:  # 单次试验异常记为失败
                reason, interrupts, err = f"exception: {type(exc).__name__}: {exc}", [], exc
            finally:
                scene.sim.pre_step.remove(perturb)
            s.clock.sleep_until_s(s.clock.now_s() + 1.0)
            ok = task_success(s, succ["object"], succ["target"], float(succ.get("radius_m", 0.05)))
            po, pt = (
                scene.object_pose(succ["object"])[:3, 3],
                scene.object_pose(succ["target"])[:3, 3],
            )
            tp = raw_base.true_pose()
            est = agent.navigator.pose()
            info = {
                "system": system,
                "place_error_cm": round(float(np.linalg.norm(po[:2] - pt[:2]) * 100), 2),
                "loc_error_cm": round(math.hypot(est.x_m - tp.x_m, est.y_m - tp.y_m) * 100, 2),
                "recoveries": dict(mission.stats),
                "interrupts": interrupts,
                "soc_end": round(agent.battery.soc(), 3) if agent.battery else None,
                "cube_offset_m": [round(float(dx), 3), round(float(dy), 3)],
                "dropped": bool(drop_state["done"]),
            }
            results.append(
                TrialResult(
                    index=i,
                    condition=cond["name"],
                    repeat=k,
                    seed=seed,
                    status="succeeded" if ok else "failed",
                    reason="placed" if ok else reason,
                    duration_s=round(s.clock.now_s() - t_sim, 2),
                    steps=0,
                    info=info,
                )
            )
            fdet.write(
                json.dumps(
                    {
                        "index": i,
                        "condition": cond["name"],
                        "success": ok,
                        "reason": reason,
                        **info,
                        "wall_s": round(time.perf_counter() - t_wall, 1),
                        "log": list(agent.log),
                        "assembly_drift": {k: list(v) for k, v in asm.drift().items()},
                    },  # 迭代 v13
                    ensure_ascii=False,
                )
                + "\n"
            )
            fdet.flush()
            rec = ",".join(f"{kk}={vv}" for kk, vv in mission.stats.items()) or "-"
            print(
                f"[{i + 1}/{len(order)}] {system} {cond['name']:<16} {'成功' if ok else '失败'}  放置误差 {info['place_error_cm']:.1f} cm  "
                f"定位误差 {info['loc_error_cm']:.1f} cm  恢复 {rec}  仿真 {s.clock.now_s() - t_sim:.0f} s"
                + ("" if ok else f"  原因 {reason[:80]}"),
                flush=True,
            )
            _ = err
    tele = summarize_events(read_events(out / "telemetry.jsonl"))
    (out / "telemetry_summary.json").write_text(
        json.dumps(tele, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = summarize(
        results,
        f"humanoid_v2[{system}]",
        fp,
        len(order),
        [c["name"] for c in conds],
        metadata={
            "protocol": str(a.protocol),
            "system": system,
            "wall_s": round(time.perf_counter() - t_start, 1),
            "recoveries": tele["recoveries"],
            "failure_reasons": tele["failure_reasons"],
            "localization_error_m": tele["localization_error_m"],
        },
    )
    write_report(report, results, out)
    print((out / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
