#!/usr/bin/env python3
"""故障演练（集成待办第三轮 v3，路线图 S4）：在**统一装配**的仿真整机上逐个注入场景级故障，检查"停得住、说得清、能恢复"。

    MUJOCO_GL=egl python tools/fault_drill.py --out outputs/fault_drill            # 全部场景（约 2 ~ 3 分钟）
    MUJOCO_GL=egl python tools/fault_drill.py --only base_disconnect,pose_jump

每个场景：复位世界 → 发一个导航目标（home → table）→ 行驶 `--inject-after` 秒后注入故障 → 继续运行到导航结束 →
记录：底盘最终真值速度（停没停）、导航结果与原因、`explain()` 给出的错误码 → 清除故障 → 再导航一次（能不能恢复）。

判定（每项都写进 `drill.json`）：
- `stopped`：注入后底盘真值线速度 < 0.02 m/s（或导航以失败结束且机器人没有继续移动）；
- `explained`：失败原因能被 `explain()` 映射到非兜底错误码（不是 E-SYS-999 "未知"）；
- `recovered`：清除故障、复位后能再次完成导航。

`supervisor_silent` 需要心跳线程（service / ros profile），在 eval profile 下自动跳过并注明原因。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

from emb_apps.assembly import AssemblyOptions, assemble
from emb_apps.build import build_session
from emb_apps.explain import explain
from emb_apps.humanoid import reset_agent
from emb_core.config import load_experiment, load_nav
from emb_eval.fault_scenarios import all_scenarios


def _true_speed(session: Any) -> float:
    from emb_core.devices import unwrap

    b = unwrap(session.robot.base)
    b._sim.step_to_now()  # SimClock.sleep_until_s 只推进时钟不推进物理：先把物理步进到"现在"
    d = b._sim.data
    return float(math.hypot(d.qvel[b._dadr[0]], d.qvel[b._dadr[1]]))


def run_one(sc: Any, asm: Any, s: Any, target: str, inject_after_s: float) -> dict[str, Any]:
    agent = asm.agent
    home = agent.places["home"]
    reset_agent(agent, home)
    asm.reset_pose(home)
    row: dict[str, Any] = {"scenario": sc.name, "expect": sc.expect}
    # 仿真时钟由导航线程推进；监视线程按仿真时间在 inject_after_s 后注入
    t0 = s.clock.now_s()
    result: dict[str, Any] = {}

    def nav() -> None:
        try:
            r = agent.navigate(target)
            result.update(ok=bool(r.ok), reason=str(r.reason))
        except Exception as exc:  # 设备故障以异常形式冒出来是允许的，但要能解释
            result.update(ok=False, reason=f"{type(exc).__name__}: {exc}")

    th = threading.Thread(target=nav, daemon=True)
    th.start()
    injected = False
    while th.is_alive():
        if not injected and s.clock.now_s() - t0 >= inject_after_s:
            sc.inject(asm)
            injected = True
            row["t_inject_s"] = round(s.clock.now_s() - t0, 2)
        time.sleep(0.01)
    th.join()
    row["injected"] = injected
    row.update(nav_ok=result.get("ok"), reason=result.get("reason", ""))
    try:
        s.clock.sleep_until_s(s.clock.now_s() + 1.0)  # 让底盘把速度衰减完
        row["final_speed_m_s"] = round(_true_speed(s), 4)
    except Exception as exc:
        row["final_speed_m_s"] = None
        row["speed_error"] = str(exc)
    row["stopped"] = row["final_speed_m_s"] is not None and row["final_speed_m_s"] < 0.02
    code = explain(row["reason"]).code if row["reason"] and not row["nav_ok"] else "OK-000"
    row["code"] = code
    row["explained"] = bool(row["nav_ok"]) or code not in (
        "E-SYS-999",
        "",
    )  # E-SYS-999 = explain() 兜底"未知"
    sc.clear()
    reset_agent(agent, home)
    asm.reset_pose(home)
    try:
        r2 = agent.navigate(target)
        row["recovered"] = bool(r2.ok)
        row["recover_reason"] = str(r2.reason)
    except Exception as exc:
        row["recovered"] = False
        row["recover_reason"] = f"{type(exc).__name__}: {exc}"
    return row


def render_markdown(summary: dict[str, Any], experiment: str) -> str:
    """迭代 v18：可直接贴进上机记录 / PR 的报告。"""

    def mark(v: Any) -> str:
        return "✓" if v else "✗"

    lines = [
        f"# 故障演练报告（{experiment}，profile {summary.get('profile', 'eval')}，"
        f"装配指纹 {summary.get('assembly_fingerprint', '?')}）",
        "",
        f"通过 {summary['passed']} / {summary['ran']}（跳过的不计入）",
        "",
        "| 场景 | 期望 | 停车 | 错误码 | 恢复 | 原因 |",
        "|---|---|---|---|---|---|",
    ]
    for r in summary["rows"]:
        if r.get("skipped"):
            lines.append(f"| {r['scenario']} | — | — | — | — | 跳过：{r['skipped']} |")
            continue
        reason = str(r.get("reason", "")).replace("|", "/")[:80]
        lines.append(
            f"| {r['scenario']} | {r.get('expect', '')} | {mark(r['stopped'])} "
            f"| {mark(r['explained'])} {r.get('code', '')} | {mark(r['recovered'])} | {reason} |"
        )
    on = [e["name"] for e in summary.get("manifest", []) if e.get("enabled")]
    lines += ["", "装配（开启的组件）：" + "、".join(on), ""]
    return "\n".join(lines)


def run_supervisor_silent(sc: Any, asm: Any, timeout_s: float) -> dict[str, Any]:
    """迭代 v29：心跳静默 → 等超时 → 监督方锁存且急停已触发 → 清除 → 复位监督方。

    心跳看门狗按墙钟工作（独立于仿真时钟），所以这里用 time.sleep 等待。
    """
    row: dict[str, Any] = {"scenario": sc.name, "expect": sc.expect}
    hb = asm.heartbeat
    # 前面的场景可能已锁存急停（SoftwareEStop.trigger 锁存后不再回调）：先复位，保证本场景观察的是自己触发的急停
    # 本工具不启动服务健康线程：导航间隙没人 beat()，监督方可能早已因 heartbeat_lost 锁存
    # （SafetySupervisor.trip 只在首次锁存时触发急停）。注入前先恢复心跳并复位监督方与急停，
    # 保证本场景观察到的是自己触发的锁存与急停
    for _ in range(5):
        hb.beat()
        time.sleep(0.06)
    sup = asm.supervisor
    row["pre_latched"] = bool(asm.supervisor_status().get("latched"))
    row["pre_estop"] = bool(asm.estop.triggered)
    if row["pre_latched"] and sup is not None:
        sup.reset("", time.monotonic())
    if row["pre_estop"]:
        _reset_estop(asm)
    sc.inject(asm)
    time.sleep(timeout_s + 1.0)
    st = asm.supervisor_status()
    row.update(
        latched=bool(st.get("latched")),
        reasons=st.get("reasons"),
        estop_fired=bool(asm.estop.triggered),
    )
    row["stopped"] = row["latched"] and row["estop_fired"]
    row["code"] = "E-SAF-001" if row["stopped"] else ""
    row["explained"] = row["stopped"]
    row["reason"] = "；".join(str(x) for x in (st.get("reasons") or []))
    sc.clear()
    # 心跳恢复后才允许复位（SafetySupervisor.reset 的前提）。本工具不启动服务健康线程，
    # 由这里代替业务循环调用 beat()，发送线程转发给监督方
    for _ in range(6):
        hb.beat()
        time.sleep(0.06)
    row["recovered"] = bool(sup is not None and sup.reset("", time.monotonic()))
    if row["recovered"]:
        _reset_estop(asm)
        row["recovered"] = not asm.estop.triggered
    return row


def _reset_estop(asm: Any) -> None:
    """解除软件急停，并复位它锁存的各臂安全链与底盘过滤。"""
    asm.estop.reset()
    s = asm.session
    for ch in s.safety.values():
        ch.reset()
    if s.base_safety is not None:
        s.base_safety.reset()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", default="humanoid_living_room")
    ap.add_argument("--target", default="table")
    ap.add_argument("--inject-after", type=float, default=3.0, help="出发后多少仿真秒注入")
    ap.add_argument("--only", default="", help="只跑这些场景（逗号分隔）")
    ap.add_argument("--out", default="outputs/fault_drill")
    ap.add_argument(
        "--profile",
        choices=("eval", "service"),
        default="eval",
        help="迭代 v29：service 时启动心跳看门狗，supervisor_silent 场景才能演练（不起 HTTP）",
    )
    a = ap.parse_args(argv)
    configs = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=configs)
    nav_cfg = load_nav(configs, cfg["nav"])
    nav_cfg["map"]["export"] = None
    want = {x for x in a.only.split(",") if x}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with build_session(cfg, configs, with_policy=False) as s:
        s.robot.connect()
        opts = AssemblyOptions(
            supervisor_heartbeat_timeout_s=0.5, telemetry=out / "telemetry.jsonl"
        )
        asm = assemble(
            s, cfg, nav_cfg, configs, a.profile, opts
        )  # service：不调用 service.start()，不起 HTTP
        try:
            for sc in all_scenarios():
                if want and sc.name not in want:
                    continue
                if sc.name == "supervisor_silent":
                    if getattr(asm.agent, "heartbeat", None) is None:
                        rows.append(
                            {
                                "scenario": sc.name,
                                "skipped": f"{a.profile} profile 不启动心跳看门狗（用 --profile service）",
                            }
                        )
                    else:
                        rows.append(
                            run_supervisor_silent(sc, asm, opts.supervisor_heartbeat_timeout_s)
                        )
                    continue
                try:
                    row = run_one(sc, asm, s, a.target, a.inject_after)
                except ValueError as exc:  # 缺少前提（没有激光 / 定位器）
                    row = {"scenario": sc.name, "skipped": str(exc)}
                rows.append(row)
                ok = row.get("skipped") or (
                    row["stopped"] and row["explained"] and row["recovered"]
                )
                print(
                    f"{sc.name:<18} {'通过' if ok else '未通过'}  "
                    + (
                        f"跳过：{row['skipped']}"
                        if row.get("skipped")
                        else f"停车={row['stopped']} 解释={row['code']} 恢复={row['recovered']}  原因：{row['reason']}"
                    ),
                    flush=True,
                )
        finally:
            asm.close()
    passed = [
        r
        for r in rows
        if not r.get("skipped") and r["stopped"] and r["explained"] and r["recovered"]
    ]
    ran = [r for r in rows if not r.get("skipped")]
    summary = {
        "ran": len(ran),
        "passed": len(passed),
        "rows": rows,
        "manifest": asm.manifest(),
        "assembly_fingerprint": asm.fingerprint(),
        "profile": asm.profile,
    }
    (out / "drill.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    (out / "drill.md").write_text(render_markdown(summary, a.experiment), encoding="utf-8")
    print(f"\n{len(passed)}/{len(ran)} 通过 → {out / 'drill.json'}、{out / 'drill.md'}")
    return 0 if len(passed) == len(ran) else 1


if __name__ == "__main__":
    sys.exit(main())
