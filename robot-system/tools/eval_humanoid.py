#!/usr/bin/env python3
"""轮式人形机器人移动操作评测（ADR-0020）：多次试验，报告成功率（Wilson 95% 区间）、导航精度、用时。

    source tools/env.sh
    $EMB_PY tools/eval_humanoid.py --trials 20 --out outputs/eval_humanoid
    $EMB_PY tools/eval_humanoid.py --experiment single_arm_living_room --baseline-manifest none \
        --trials 50 --out outputs/eval_single_arm                        # 轮式单臂（ADR-0029）

每次试验：场景复位（域随机化：光照、摩擦）→ 物体在餐桌南沿按条件随机摆放 → 机器人从客厅出发 →
执行指令"把红色方块放到碗里"（规划 → 导航 → 感知 → 抓取 → 导航 → 放置）→ 真值判定。
条件：
- `seen`：方块在默认位置附近 ±2 cm；
- `shifted`：方块沿桌沿偏移 ±6 cm（考察选臂和逆运动学）；
- `odom_noise`：里程计漂移（定位不准时靠感知重新定位物体）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np

from emb_apps.assembly import assemble
from emb_apps.build import build_session
from emb_apps.humanoid import reset_world, task_success
from emb_core.config import load_experiment, load_nav
from emb_eval.stats import wilson_interval

CONDITIONS = {
    "seen": {"jitter_m": 0.02, "shift_m": 0.0, "odom_noise": 0.0},
    "shifted": {"jitter_m": 0.02, "shift_m": 0.06, "odom_noise": 0.0},
    "odom_noise": {"jitter_m": 0.02, "shift_m": 0.0, "odom_noise": 0.01},
}
CUBE_XY = (2.46, 8.42)
BASELINE_MANIFEST = ROOT / "docs" / "experiments" / "baselines" / "humanoid_manifest.json"


def _compare_baseline(manifest: list, path: Path, write: bool) -> str:  # type: ignore[type-arg]
    """迭代 v19：与基线装配清单比较，返回 Markdown（空串 = 没有基线）；write=True 时把本次清单写成基线。"""
    from emb_eval.manifest_diff import compare, load

    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"已写入基线装配清单 {path}", flush=True)
        return ""
    if not path.is_file():
        print(f"没有基线装配清单 {path}（--write-baseline-manifest 生成）", flush=True)
        return ""
    md = compare(load(path), manifest).render_markdown()
    print(md, flush=True)
    return md


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=10, help="每个条件的试验数")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--instruction", default="把红色方块放到碗里")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--experiment",
        default="humanoid_living_room",
        help="configs/experiment/<名>.yaml；轮式单臂用 single_arm_living_room",
    )
    ap.add_argument("--out", default="outputs/eval_humanoid")
    ap.add_argument(
        "--baseline-manifest",
        default=str(BASELINE_MANIFEST),
        help="迭代 v19：与这份装配清单比较（不存在时跳过；none = 不比较）",
    )
    ap.add_argument("--write-baseline-manifest", action="store_true", help="把本次装配清单写成基线")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=configs)
    nav_cfg = load_nav(configs, cfg["nav"])
    rng = np.random.default_rng(a.seed)
    rows = []
    t_start = time.perf_counter()
    with (
        build_session(cfg, configs, with_policy=False) as s,
        (out / "trials.jsonl").open("w", encoding="utf-8") as f,
    ):
        s.robot.connect()
        asm = assemble(s, cfg, nav_cfg, configs, profile="eval")  # 与 serve-robot 同一套装配
        agent = asm.agent
        (out / "manifest.json").write_text(
            json.dumps(asm.manifest(), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print("装配清单：\n" + asm.render_manifest(), flush=True)
        manifest_diff = (
            ""
            if a.baseline_manifest == "none"
            else _compare_baseline(
                asm.manifest(), Path(a.baseline_manifest), a.write_baseline_manifest
            )
        )
        fingerprint = asm.fingerprint()
        print(f"装配指纹 {fingerprint}", flush=True)
        base = s.robot.base.inner
        names = [c for c in a.conditions.split(",") if c]
        order = [(c, k) for k in range(a.trials) for c in names]
        for i, (cond, _k) in enumerate(order):
            spec = CONDITIONS[cond]
            base._odom_noise = float(spec["odom_noise"])
            base._rng = np.random.default_rng(int(a.seed * 1000 + i))  # 每次试验的里程计噪声可复现
            dx = rng.uniform(-spec["jitter_m"], spec["jitter_m"]) + (
                rng.choice([-1, 1]) * spec["shift_m"]
            )
            dy = rng.uniform(-spec["jitter_m"], spec["jitter_m"])
            reset_world(
                s,
                agent.places["home"],
                seed=int(a.seed * 1000 + i),
                object_xy={"cube": (CUBE_XY[0] + dx, CUBE_XY[1] + dy)},
            )
            asm.reset_pose(agent.places["home"])  # 融合定位不能沿用上一次试验的状态
            # 清空语义地图与抓持状态（每次试验从零开始感知）
            for label in ("cube", "cup", "bowl"):
                agent.object_map.forget(label)
            agent.manip.holding = {arm: None for arm in agent.manip.holding}
            agent.log.clear()
            t_sim, t_wall = s.clock.now_s(), time.perf_counter()
            try:
                res = agent.run(a.instruction)
                err = None
            except Exception as exc:  # 单次试验异常记为失败，继续评测
                res, err = None, f"{type(exc).__name__}: {exc}"
            s.clock.sleep_until_s(s.clock.now_s() + 1.0)
            ok = task_success(s, "cube", "bowl")
            nav = [st.result.info for st in (res.steps if res else []) if st.skill == "navigate_to"]
            p, t = (
                s.extras["scene"].object_pose("cube")[:3, 3],
                s.extras["scene"].object_pose("bowl")[:3, 3],
            )
            row = {
                "index": i,
                "condition": cond,
                "success": ok,
                "executor_success": bool(res and res.success),
                "reason": err or (res.reason if res else ""),
                "place_error_cm": float(np.linalg.norm(p[:2] - t[:2]) * 100),
                "nav_final_error_cm": [
                    round(float(n.get("final_error_m", float("nan"))) * 100, 2) for n in nav
                ],
                "nav_path_m": [round(float(n.get("path_length_m", 0.0)), 2) for n in nav],
                "sim_s": round(s.clock.now_s() - t_sim, 2),
                "wall_s": round(time.perf_counter() - t_wall, 2),
                "cube_offset_m": [round(float(dx), 3), round(float(dy), 3)],
                "log": list(agent.log),
                # 迭代 v13：本回合结束时运行中挂载与装配基线的差异（非空 = 测的已不是装配出来的那台机器人）
                "assembly_drift": {k: list(v) for k, v in asm.drift().items()},
            }
            if row["assembly_drift"]:
                print(f"  ！挂载漂移：{row['assembly_drift']}", flush=True)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"[{i + 1}/{len(order)}] {cond:<10} {'成功' if ok else '失败'}  放置误差 {row['place_error_cm']:.1f} cm  "
                f"导航终点误差 {row['nav_final_error_cm']} cm  仿真 {row['sim_s']} s  {row['reason'] if not ok else ''}",
                flush=True,
            )
    summary = {
        "instruction": a.instruction,
        "experiment": a.experiment,
        "trials_per_condition": a.trials,
        "wall_s": round(time.perf_counter() - t_start, 1),
        "conditions": {},
        "rounds_with_drift": sum(1 for r in rows if r.get("assembly_drift")),
        "manifest_diff": manifest_diff,
        "assembly_fingerprint": fingerprint,
        "build": __import__("emb_apps.build_info", fromlist=["build_info"]).build_info(),
    }  # 迭代 v44
    lines = [
        "# 轮式人形机器人移动操作评测",
        "",
        f"- 指令：{a.instruction}",
        f"- 每条件 {a.trials} 次，总墙钟 {summary['wall_s']} s",
        "",
        "| 条件 | 成功率（Wilson 95%） | 放置误差中位数 (cm) | 导航终点误差中位数 (cm) | 平均仿真用时 (s) |",
        "|---|---|---|---|---|",
    ]
    for cond in [c for c in a.conditions.split(",") if c]:
        rs = [r for r in rows if r["condition"] == cond]
        p = wilson_interval(sum(r["success"] for r in rs), len(rs))
        nav_err = [e for r in rs for e in r["nav_final_error_cm"] if not math.isnan(e)]
        summary["conditions"][cond] = {
            "successes": p.successes,
            "trials": p.trials,
            "rate": p.rate,
            "ci95": [p.low, p.high],
            "place_error_cm_median": float(np.median([r["place_error_cm"] for r in rs]))
            if rs
            else None,
            "nav_error_cm_median": float(np.median(nav_err)) if nav_err else None,
            "sim_s_mean": float(np.mean([r["sim_s"] for r in rs])) if rs else None,
        }
        c = summary["conditions"][cond]

        def _f(v: float | None) -> str:  # 一次导航都没完成（例如渲染初始化失败）时为 None
            return "-" if v is None else f"{v:.1f}"

        lines.append(
            f"| {cond} | {p} | {_f(c['place_error_cm_median'])} | {_f(c['nav_error_cm_median'])} | {_f(c['sim_s_mean'])} |"
        )
    allp = wilson_interval(sum(r["success"] for r in rows), len(rows))
    summary["overall"] = {
        "successes": allp.successes,
        "trials": allp.trials,
        "rate": allp.rate,
        "ci95": [allp.low, allp.high],
    }
    lines += ["", f"总体：{allp}"]
    if manifest_diff:
        lines += ["", manifest_diff]
    if summary["rounds_with_drift"]:
        lines += [
            "",
            f"**注意：{summary['rounds_with_drift']} 个回合结束时挂载与装配基线不一致**（见 trials.jsonl 的 assembly_drift）",
        ]
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if allp.successes == allp.trials else 1


if __name__ == "__main__":
    sys.exit(main())
