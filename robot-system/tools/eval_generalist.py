#!/usr/bin/env python3
"""通用能力评测（ADR-0023）：未注册物体 + 自由说法 + 指代 + 追问 + 任意台面，按条件报告成功率（Wilson 区间）。

    MUJOCO_GL=egl python tools/eval_generalist.py --out outputs/eval_generalist [--trials 1]

每个用例：复位世界 → 机器人巡视各台面建立场景图 → 下达自然语言指令 →（需要时自动回答追问）→ 仿真真值判定。
用例里的物体大多**不在原型库中**（黄色方块、红杯子、紫盒子、橙罐子），说法也不在旧规则的句式里。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))

import numpy as np

# (编号, 能力条件, 指令, 追问时的回答（可选，按场景图描述里的颜色选）, 判定)
# 判定：("on", 物体 body, 支撑面 id) / ("in", 物体, 容器 body) / ("none",) 只看成功 / ("reject",) 应拒绝
CASES = [
    ("C1", "已注册物体·新说法", "帮我把那个红色的小方块扔到碗里去", None, ("in", "cube", "bowl")),
    (
        "C2",
        "未注册物体·颜色指代",
        "把黄色的方块放到柜台上",
        None,
        ("on", "yellow_block", "counter"),
    ),
    # 餐桌上有两个红色的东西（已注册的红方块、未注册的红杯子）→ 必须追问；回答"中等"（杯子比方块大）
    ("C3", "指代歧义→追问→回答", "把红色的东西放到柜台上", "中等", ("on", "red_cup2", "counter")),
    (
        "C4",
        "未注册物体·跨台面",
        "把书桌上那个紫色的东西拿到餐桌上",
        None,
        ("on", "purple_box", "table"),
    ),
    ("C5", "未注册物体·放进容器", "把橙色的罐子放进碗里", None, ("in", "orange_can", "bowl")),
    ("C6", "找东西", "绿色的杯子在哪", None, ("none",)),
    ("C7", "听不懂→不执行", "给我唱首歌", None, ("reject",)),
]

SURFACE_Z = {"table": 0.751, "counter": 0.92, "desk": 0.75, "tv_stand": 0.45}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d


def judge(session, g, check) -> tuple[bool, str]:  # type: ignore[no-untyped-def]
    scene = session.extras["scene"]
    kind = check[0]
    if kind in ("none", "reject"):
        return True, ""
    obj = scene.object_pose(check[1])[:3, 3]
    if kind == "in":
        c = scene.object_pose(check[2])[:3, 3]
        d = float(np.linalg.norm(obj[:2] - c[:2]))
        return d < 0.05 and obj[2] > c[2] - 0.03, f"离容器中心 {d * 100:.1f} cm"
    if kind == "on":
        s = g.world.surfaces[check[2]]
        ok = s.contains_xy(float(obj[0]), float(obj[1]), pad=0.0) and abs(obj[2] - s.z_m) < 0.08
        return bool(ok), f"位置 {np.round(obj, 3).tolist()}"
    return False, "未知判定"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", default="humanoid_general")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument(
        "--first-seed", type=int, default=0, help="第一次试验的随机种子（复现某次试验用）"
    )
    ap.add_argument("--cases", default="", help="只跑这些用例，逗号分隔（如 C1,C3）")
    ap.add_argument("--out", default="outputs/eval_generalist")
    a = ap.parse_args(argv)

    from emb_apps.assembly import AssemblyOptions, assemble
    from emb_apps.build import build_session
    from emb_apps.generalist import reset_generalist
    from emb_apps.humanoid import reset_agent
    from emb_core.config import load_experiment, load_nav

    root = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=root)
    nav_cfg = load_nav(root, cfg["nav"])
    session = build_session(cfg, root, with_policy=False)
    session.robot.connect()
    asm = assemble(
        session, cfg, nav_cfg, root, profile="eval", options=AssemblyOptions(generalist=True)
    )
    agent, g = asm.agent, asm.generalist
    print("装配清单：\n" + asm.render_manifest(), flush=True)
    home = agent.places["home"]
    want = {c.strip() for c in a.cases.split(",") if c.strip()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t_all = time.perf_counter()
    try:
        for trial in range(a.first_seed, a.first_seed + a.trials):
            for cid, cond, text, reply, check in CASES:
                if want and cid not in want:
                    continue
                reset_agent(agent, home, seed=trial)
                reset_generalist(g)
                t0 = time.perf_counter()
                for sid in (
                    "table",
                    "counter",
                    "desk",
                ):  # 巡视建立世界模型（真机上是开机巡视 / 持续更新）
                    g.look_at(sid)
                agent.navigate("home")
                if os.environ.get("EMB_DEBUG_WORLD"):
                    scene = session.extras["scene"]
                    for o in g.snapshot():
                        print(
                            "  [dbg world]",
                            o["id"],
                            o["category"],
                            o["color"],
                            o["size"],
                            o["surface"],
                            [round(v, 3) for v in o["position"]],
                            flush=True,
                        )
                    for n in scene.object_names:
                        print(
                            "  [dbg truth]",
                            n,
                            np.round(scene.object_pose(n)[:3, 3], 3).tolist(),
                            flush=True,
                        )
                res = g.handle(text)
                asked = res.clarification.question if res.clarification else ""
                if res.clarification is not None and reply:
                    opt = next((o for o in res.clarification.options if reply in o["label"]), None)
                    res = g.answer(opt["value"]) if opt else res
                if check[0] == "reject":
                    ok, detail = (
                        (not res.success and res.reason.startswith("planning_failed")),
                        res.reason,
                    )
                elif check[0] == "none":
                    ok, detail = res.success, "；".join(res.notes)
                else:
                    session.clock.sleep_until_s(session.clock.now_s() + 1.0)
                    ok, detail = judge(session, g, check)
                    ok = ok and res.success
                    detail = f"{res.reason}；{detail}"
                row = {
                    "trial": trial,
                    "case": cid,
                    "condition": cond,
                    "instruction": text,
                    "success": bool(ok),
                    "asked": asked,
                    "detail": detail,
                    "plan": res.plan,
                    "wall_s": round(time.perf_counter() - t0, 1),
                }
                if not ok:
                    row["log"] = list(agent.log[-12:])
                rows.append(row)
                print(
                    f"[{cid}] {'✓' if ok else '✗'} {text}  {('追问：' + asked) if asked else ''}  {detail}",
                    flush=True,
                )
                for line in row.get("log", []):
                    print(f"      | {line}", flush=True)
    finally:
        session.close()
    k = sum(r["success"] for r in rows)
    lo, hi = wilson(k, len(rows))
    summary = {
        "success": k,
        "total": len(rows),
        "wilson95": [round(lo, 3), round(hi, 3)],
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    (out / "results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"总计 {k}/{len(rows)}，Wilson 95% [{lo:.1%}, {hi:.1%}]，用时 {summary['wall_s']} s → {out / 'results.json'}"
    )
    return 0 if k == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
