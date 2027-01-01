#!/usr/bin/env python3
"""真机整机任务评测（ADR-0029）：人工复位、人工判定，指标与仿真 M1 同口径（成功率 Wilson 95%、假完成次数）。

    PY=$EMB_PY
    $PY tools/eval_real_mission.py --experiment single_arm_real_full --protocol configs/eval/real_single_arm_v1.yaml \\
        --out $EMB_DATA_DIR/eval_real/$(date +%F)
    $PY tools/eval_real_mission.py --experiment single_arm_living_room --trials 1 --out outputs/eval_real_sim   # 仿真上验证本脚本

每次试验：操作员按条件摆放物体（提示里给出位置）→ 回车确认现场安全 → 机器人从 home 出发执行指令 →
结束后操作员判定 `s` 成功 / `f` 失败 / `i` 人工干预（附原因）。**机器人自己报告的结果只记录、不参与判定**：
"机器人报成功但操作员判失败"计为假完成（M1 同一项，仿真里修复前 4 次、修复后 0 次）。
仿真实验上运行时，判定改用场景真值（`task_success`），用于验证评测流程本身。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

from emb_eval.human_task import INTERVENTION_REASONS
from emb_eval.stats import wilson_interval

Prompt = Callable[[str], str]


def ask_judgement(prompt: Prompt) -> tuple[str, str]:
    """操作员判定 → ("success" | "failure" | "intervention", 干预原因)。输入不合法时重问。"""
    while True:
        a = prompt("判定：s 成功 / f 失败 / i 人工干预 > ").strip().lower()
        if a in ("s", "f"):
            return ("success" if a == "s" else "failure"), ""
        if a == "i":
            r = prompt(f"干预原因 {list(INTERVENTION_REASONS)} > ").strip()
            return "intervention", r if r in INTERVENTION_REASONS else "other"


def run_trials(
    run_once: Callable[[str], tuple[bool, str]],
    prompt: Prompt,
    conditions: Sequence[Mapping[str, Any]],
    trials: int,
    instruction: str,
    judge: Callable[[], tuple[str, str]] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """条件交替执行（每轮每个条件各一次，避免"先做完简单条件"的时间漂移）。

    `run_once(instruction) -> (机器人自报成功, 原因)`；`judge()` 为空时向操作员询问。
    """
    rows = []
    order = [(c, k) for k in range(trials) for c in conditions]
    for i, (cond, k) in enumerate(order):
        prompt(
            f"[{i + 1}/{len(order)}] 条件 {cond['name']}：{cond.get('setup', '')}。摆好后手放急停，回车开始 > "
        )
        t0 = time.monotonic()
        try:
            claimed, reason = run_once(instruction)
            err = ""
        except Exception as exc:  # 单次异常记为机器人报失败，继续评测
            claimed, reason, err = False, "", f"{type(exc).__name__}: {exc}"
        wall = time.monotonic() - t0
        verdict, why = judge() if judge is not None else ask_judgement(prompt)
        note = "" if judge is not None else prompt("备注（可空）> ").strip()
        row = {
            "index": i,
            "condition": cond["name"],
            "round": k,
            "judgement": verdict,
            "success": verdict == "success",
            "robot_claimed_success": bool(claimed),
            "false_completion": bool(claimed) and verdict != "success",
            "intervention_reason": why,
            "robot_reason": err or reason,
            "operator_note": note,
            "wall_s": round(wall, 1),
        }
        rows.append(row)
        if on_row is not None:
            on_row(row)
    return rows


def summarize(rows: Sequence[Mapping[str, Any]], conditions: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"conditions": {}}
    for c in conditions:
        rs = [r for r in rows if r["condition"] == c]
        p = wilson_interval(sum(r["success"] for r in rs), len(rs))
        out["conditions"][c] = {
            "successes": p.successes,
            "trials": p.trials,
            "ci95": [p.low, p.high],
            "interventions": sum(r["judgement"] == "intervention" for r in rs),
            "false_completions": sum(r["false_completion"] for r in rs),
        }
    allp = wilson_interval(sum(r["success"] for r in rows), len(rows))
    out["overall"] = {
        "successes": allp.successes,
        "trials": allp.trials,
        "ci95": [allp.low, allp.high],
        "intervention_rate": (sum(r["judgement"] == "intervention" for r in rows) / len(rows))
        if rows
        else 0.0,
        "false_completions": sum(r["false_completion"] for r in rows),
    }
    return out


def render(summary: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    lines = [
        "# 真机整机任务评测（人工判定）",
        "",
        *(f"- {k}：{v}" for k, v in meta.items()),
        "",
        "| 条件 | 成功（Wilson 95%） | 人工干预 | 假完成（机器人报成功、实际失败） |",
        "|---|---|---|---|",
    ]
    for c, s in summary["conditions"].items():
        lines.append(
            f"| {c} | {s['successes']}/{s['trials']} [{s['ci95'][0]:.1%}, {s['ci95'][1]:.1%}] | "
            f"{s['interventions']} | {s['false_completions']} |"
        )
    o = summary["overall"]
    lines += [
        "",
        f"总体：{o['successes']}/{o['trials']} [{o['ci95'][0]:.1%}, {o['ci95'][1]:.1%}]，"
        f"人工干预率 {o['intervention_rate']:.1%}，假完成 {o['false_completions']} 次",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from emb_core.config import load_experiment, load_nav, load_yaml

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", default="single_arm_real_full")
    ap.add_argument(
        "--protocol", default=str(ROOT / "configs" / "eval" / "real_single_arm_v1.yaml")
    )
    ap.add_argument("--trials", type=int, default=None, help="覆盖协议的每条件次数")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    proto = load_yaml(Path(a.protocol))
    trials = int(a.trials or proto["trials_per_condition"])
    configs = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=configs)
    nav = load_nav(configs, cfg["nav"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from emb_apps.assembly import assemble
    from emb_apps.build import build_session
    from emb_apps.humanoid import reset_agent, task_success
    from emb_apps.mission import MissionAgent

    with (
        build_session(cfg, configs, with_policy=False) as s,
        (out / "trials.jsonl").open("w", encoding="utf-8") as f,
    ):
        s.robot.connect()
        asm = assemble(s, cfg, nav, configs, profile="eval")
        agent = asm.agent
        mission = MissionAgent(agent, agent.battery)
        sim = s.is_sim
        if not sim:
            from emb_apps.humanoid import start_on_robot

            if not start_on_robot(agent):
                print("激光重定位失败：把机器人放回 home 再试", file=sys.stderr)
                return 1

        def run_once(instruction: str) -> tuple[bool, str]:
            if sim:
                reset_agent(agent, agent.places["home"])
            r = mission.run(instruction)
            if not sim:
                agent.navigate("home")
            return bool(r.success), str(r.reason)

        judge = (
            (lambda: ("success" if task_success(s, "cube", "bowl") else "failure", ""))
            if sim
            else None
        )
        prompt: Prompt = (lambda msg: "") if sim else input

        def write(row: dict[str, Any]) -> None:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"  → {row['judgement']}（机器人报 {'成功' if row['robot_claimed_success'] else '失败'}）",
                flush=True,
            )

        rows = run_trials(
            run_once, prompt, proto["conditions"], trials, proto["instruction"], judge, write
        )
        fingerprint = asm.fingerprint()
        asm.close()
    names = [c["name"] for c in proto["conditions"]]
    summary = summarize(rows, names)
    meta = {
        "实验": a.experiment,
        "协议": f"{Path(a.protocol).name}（每条件 {trials} 次）",
        "指令": proto["instruction"],
        "判定": "场景真值（仿真，仅验证流程）" if sim else "操作员",
        "装配指纹": fingerprint,
        "日期": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (out / "summary.json").write_text(
        json.dumps({**summary, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "report.md").write_text(render(summary, meta), encoding="utf-8")
    print(render(summary, meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
