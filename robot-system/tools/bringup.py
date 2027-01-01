#!/usr/bin/env python3
"""实体机器人分级上电验收（ADR-0022）：从"只读"到"整机任务"逐级放开，每级通过才允许进入下一级。

    PY=$EMB_PY
    $PY tools/bringup.py --experiment humanoid_real --level 0     # 只读：设备在线、频率、标定文件
    $PY tools/bringup.py --experiment humanoid_real --level 1     # 急停：软件急停 + 硬件急停回路（需要操作员按急停）
    $PY tools/bringup.py --experiment humanoid_real --level 2     # 手臂：小幅关节运动（±0.1 rad），安全链生效
    $PY tools/bringup.py --experiment humanoid_real --level 3     # 底盘：原地 ±30° 转动、前后 10 cm，里程计与激光一致
    $PY tools/bringup.py --experiment humanoid_real --level 4     # 定位：激光重定位 + 在地图中走到一个地点
    $PY tools/bringup.py --experiment humanoid_real --level 5     # 感知：头部相机检测注册过的物体，与操作员确认
    $PY tools/bringup.py --experiment humanoid_real --level 6     # 整机：一条完整指令（抓取放置），操作员手放急停

结果写入 `$EMB_DATA_DIR/bringup/<日期>_L<级别>.json`；第 N 级要求 N−1 级已有当天的通过记录（`--force` 跳过，不推荐）。
每一级运动前都会提示并等待操作员确认（回车），确认时手必须放在硬件急停上。
仿真里同样能跑（`--experiment humanoid_living_room`），用于验证本脚本本身。
无硬件干跑（ADR-0029）：`--experiment single_arm_dryrun --dry-run`，真实驱动 + 假传输层（`emb_hal.fakes`），
操作员确认自动通过、L1 硬件急停由假下位机模拟；记录写在 `bringup/dryrun/`，不计入真机的逐级通过记录。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np

from emb_core.config import load_experiment, load_yaml
from emb_core.types import BaseVelocity, JointCommand

LOG_DIR = Path(os.environ.get("EMB_DATA_DIR", ROOT / "outputs")) / "bringup"


class Check:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> bool:
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"  [{'通过' if ok else '失败'}] {name}  {detail}", flush=True)
        return ok

    @property
    def ok(self) -> bool:
        return all(i["ok"] for i in self.items)


DRY_RUN = False


def confirm(msg: str, sim: bool) -> None:
    if sim or DRY_RUN:
        print(f"  （{'干跑' if DRY_RUN else '仿真'}自动确认）{msg}")
        return
    input(f"\n>>> {msg}\n    手放在硬件急停上，回车继续（Ctrl-C 放弃）……")


def prev_passed(level: int) -> bool:
    if level == 0:
        return True
    today = dt.date.today().isoformat()
    f = LOG_DIR / f"{today}_L{level - 1}.json"
    return f.is_file() and bool(json.loads(f.read_text(encoding="utf-8")).get("ok"))


def level0(s: Any, cfg: dict[str, Any], c: Check) -> None:
    from emb_apps.selfcheck import calibration_files, run_self_check

    rep = run_self_check(
        s.robot,
        s.safety,
        calibration_files(ROOT / "configs", cfg),
        samples=15,
        fps_by_stamp=not s.is_sim,
    )
    for it in rep.items:
        c.add(it.name, it.ok, it.detail)
    s.robot.connect()
    if s.robot.lidar is not None:
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < 1.0:
            a, r = s.robot.lidar.read()
            n += 1
            time.sleep(0.05)
        finite = float(np.isfinite(r).mean())
        c.add("激光雷达数据", finite > 0.3, f"有回波比例 {finite:.0%}")
    if s.robot.battery is not None:
        v = s.robot.battery.voltage()
        c.add("电池电压", v > 21.6, f"{v:.2f} V（SoC {s.robot.battery.soc():.0%}）")


def level1(s: Any, c: Check) -> None:
    est = s.make_estop()
    est.trigger("bringup_test")
    held = all(ch.latched for ch in s.safety.values()) if s.safety else True
    c.add("软件急停锁存所有安全链", held)
    if s.base_safety is not None:
        c.add("软件急停锁存底盘安全", s.base_safety.latched)
    est.reset()
    for ch in s.safety.values():
        ch.reset()
    if s.base_safety is not None:
        s.base_safety.reset()
    if not s.is_sim and s.robot.base is not None:
        from emb_core.devices import unwrap

        mcu = getattr(unwrap(s.robot.base), "_transport", None)
        if DRY_RUN:
            mcu.press_estop()  # 假下位机：急停回路断开
            time.sleep(0.5)
        else:
            input("\n>>> 请按下硬件急停，回车……")
        try:
            s.robot.base.read_state()
            c.add("硬件急停上报", False, "底盘没有报告急停（检查急停回路接线与下位机 FLAG_ESTOP）")
        except Exception as exc:
            c.add("硬件急停上报", True, str(exc)[:60])
        if DRY_RUN:
            mcu.release_estop()
        else:
            input(">>> 松开急停，回车……")
        # 解除顺序：下位机要"回路恢复 且 收到 STOP"才清锁存；上位机故障锁存要人工 reset_fault（状态已恢复才允许）
        s.robot.base.stop()
        time.sleep(0.5)
        reset = getattr(unwrap(s.robot.base), "reset_fault", None)
        cleared = bool(reset()) if callable(reset) else True
        try:
            s.robot.base.read_state()
            c.add("急停解除", cleared, "回路恢复 + STOP + reset_fault 后底盘恢复上报")
        except Exception as exc:
            c.add("急停解除", False, str(exc)[:60])


def level2(s: Any, c: Check) -> None:
    for name, arm in s.robot.arms.items():
        q0 = np.asarray(arm.read_state().position_rad)
        confirm(f"机械臂 {name} 将在当前位置附近逐关节 ±0.1 rad 运动", s.is_sim)
        worst = 0.0
        from emb_safety.filters import JointLimitFilter

        lim = next((f for f in s.safety[name].filters if isinstance(f, JointLimitFilter)), None)
        lo = np.asarray(lim.lower_rad) + 0.02 if lim is not None else q0 - 1.0
        hi = np.asarray(lim.upper_rad) - 0.02 if lim is not None else q0 + 1.0
        for j in range(len(q0) - 1):
            for sign in (1, -1, 0):
                q = q0.copy()
                q[j] += 0.1 * sign
                q = np.clip(q, lo, hi)  # 目标本身在软限位内，才能检验"跟踪"而不是"限位裁剪"
                # 安全链限速（每步最多 max_rad_s / control_hz）→ 给足时间到位后再测稳态误差
                for _ in range(45):
                    d = s.safety[name].filter(
                        JointCommand(position_rad=q, stamp_s=s.clock.now_s()), arm.read_state()
                    )
                    arm.send_command(d.command)
                    s.clock.sleep_until_s(s.clock.now_s() + 1.0 / 30)
                err = np.abs(np.asarray(arm.read_state().position_rad) - q)
                worst = max(
                    worst, float(np.max(err[:-1]))
                )  # 夹爪单独验收（空载时可能被机械限位挡住）
        c.add(f"机械臂 {name} 跟踪", worst < 0.05, f"最大跟踪误差 {worst:.3f} rad")
        big = q0.copy()
        big[0] += 3.0
        d = s.safety[name].filter(
            JointCommand(position_rad=big, stamp_s=s.clock.now_s()), arm.read_state()
        )
        c.add(f"机械臂 {name} 安全链限幅", d.level.value >= 1, f"越界指令 → {d.level.name}")
        s.safety[name].reset()


def level3(s: Any, c: Check) -> None:
    base = s.robot.base
    confirm("底盘将原地转 ±30°、前后各 10 cm（周围 1 m 内不要有人和障碍）", s.is_sim)
    p0 = base.read_state().pose

    def drive(vx: float, wz: float, secs: float) -> None:
        t0 = s.clock.now_s()
        while s.clock.now_s() - t0 < secs:
            base.send_velocity(BaseVelocity(vx, 0.0, wz, s.clock.now_s()))
            s.clock.sleep_until_s(s.clock.now_s() + 0.05)
            if not s.is_sim:
                time.sleep(0.0)
        base.stop()
        s.clock.sleep_until_s(s.clock.now_s() + 0.5)

    from emb_core.types import wrap_angle_rad

    drive(0.0, 0.5, math.radians(30) / 0.5)
    p1 = base.read_state().pose
    turned = math.degrees(wrap_angle_rad(p1.yaw_rad - p0.yaw_rad))
    # 底盘有加速度限制与减速：实际转角会比 "角速度 × 时间" 小一些，验收看方向正确、量级正确
    c.add("原地左转 30°", 15.0 < turned < 40.0, f"{turned:.1f}°（左转为正）")
    drive(0.0, -0.5, math.radians(30) / 0.5)
    p1 = base.read_state().pose
    drive(0.1, 0.0, 1.0)
    p2 = base.read_state().pose
    fwd = (p2.x_m - p1.x_m) * math.cos(p1.yaw_rad) + (p2.y_m - p1.y_m) * math.sin(p1.yaw_rad)
    c.add("前进 10 cm", 0.05 < fwd < 0.13, f"沿机体前方 {fwd * 100:.1f} cm（前进为正）")
    drive(-0.1, 0.0, 1.0)


def level4(s: Any, agent: Any, c: Check, target: str) -> None:
    from emb_apps.humanoid import start_on_robot

    ok = start_on_robot(agent)
    c.add(
        "激光重定位",
        ok,
        f"得分 {agent.localizer.last_score:.2f}" if agent.localizer else "无定位器",
    )
    if not ok:
        return
    confirm(
        f"机器人将自主导航到 {target!r}（限速 {agent.navigator.follower.config.max_linear_m_s} m/s）",
        s.is_sim,
    )
    r = agent.navigate(target)
    c.add(
        f"导航到 {target}",
        r.ok,
        f"{r.reason}，终点误差 {r.info.get('final_error_m', float('nan')) * 100:.1f} cm",
    )


def level5(s: Any, agent: Any, c: Check) -> None:
    seen = agent.look_around(5)
    labels = sorted({lab for lab, _ in seen})
    c.add("检测到注册物体", bool(labels), ", ".join(labels) or "无")
    if not s.is_sim and labels:
        ans = input(f"\n>>> 机器人认为看到：{labels}，与实际一致吗？(y/n) ").strip().lower()
        c.add("操作员确认感知结果", ans == "y")


def level6(s: Any, agent: Any, c: Check, instruction: str) -> None:
    from emb_apps.mission import MissionAgent

    confirm(f"整机执行指令：{instruction!r}", s.is_sim)
    m = MissionAgent(agent, agent.battery)
    r = m.run(instruction)
    c.add("整机任务", r.success, f"{r.reason}；恢复 {m.stats}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--level", type=int, required=True, choices=range(7))
    ap.add_argument("--target", default="table", help="L4 导航目标")
    ap.add_argument("--instruction", default="把红色方块放到碗里", help="L6 指令")
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--dry-run", action="store_true", help="无硬件干跑（只允许 fake_* 设备的机器人配置）"
    )
    a = ap.parse_args(argv)
    global DRY_RUN, LOG_DIR
    if a.dry_run:
        DRY_RUN, LOG_DIR = True, LOG_DIR / "dryrun"
    if not a.force and not prev_passed(a.level):
        print(
            f"第 {a.level - 1} 级今天还没有通过记录（{LOG_DIR}），先完成上一级；--force 跳过",
            file=sys.stderr,
        )
        return 2
    from emb_apps.build import build_session

    configs = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=configs)
    if a.dry_run:
        r = dict(cfg["robot"])
        types = [
            str(d.get("type")) for k in ("arms", "cameras") for d in dict(r.get(k) or {}).values()
        ]
        types += [str(dict(r[k]).get("type")) for k in ("base", "lidar") if r.get(k)]
        real = [t for t in types if not t.startswith("fake_")]
        if real:
            print(f"--dry-run 只允许假设备，配置里有真实设备 {real}", file=sys.stderr)
            return 2
    s = build_session(cfg, configs, with_policy=False)
    c = Check()
    asm = None
    print(f"== 上电验收 L{a.level}（{a.experiment}，{'仿真' if s.is_sim else '实体机'}）==")
    try:
        if a.level == 0:
            level0(s, cfg, c)
        else:
            s.robot.connect()
            if s.is_sim:
                # 仿真：机器人放到场所配置的 home（世界原点可能在墙里）
                from emb_core.types import Pose2D

                home = load_yaml(configs / "nav" / f"{cfg['nav']}.yaml")["places"]["home"]
                s.extras["scene"].reset(None)
                s.robot.base.reset_pose(
                    Pose2D(float(home["x_m"]), float(home["y_m"]), float(home.get("yaw_rad", 0.0)))
                )
            if a.level == 1:
                level1(s, c)
            elif a.level == 2:
                level2(s, c)
            elif a.level == 3:
                level3(s, c)
            else:
                from emb_apps.assembly import AssemblyOptions, assemble
                from emb_apps.humanoid import reset_agent
                from emb_core.config import load_nav

                nav = load_nav(configs, cfg["nav"])
                nav["map"]["export"] = None
                # 迭代 v37：真机验收启用心跳看门狗（上层卡死 → 监督锁存）；仿真保持 eval 的可复现行为
                asm = assemble(
                    s,
                    cfg,
                    nav,
                    configs,
                    profile="eval",
                    options=AssemblyOptions(threads=not s.is_sim),
                )  # 与 serve-robot 同一套装配
                agent = asm.agent
                print(
                    f"装配指纹 {asm.fingerprint()}\n装配清单：\n" + asm.render_manifest(),
                    flush=True,
                )
                if asm.heartbeat is not None and not s.is_sim:
                    import threading

                    stop_beat = threading.Event()

                    def _beat() -> None:  # 验收步骤之间的空闲也要有业务心跳（否则监督方会锁存）
                        while not stop_beat.wait(0.5):
                            asm.heartbeat.beat()

                    threading.Thread(target=_beat, name="bringup-idle-beat", daemon=True).start()
                    asm._closers.append(stop_beat.set)
                if s.is_sim:
                    reset_agent(agent, agent.places["home"])
                if a.level == 4:
                    level4(s, agent, c, a.target)
                elif a.level == 5:
                    if not s.is_sim:
                        from emb_apps.humanoid import start_on_robot

                        start_on_robot(agent)
                    agent.navigate(a.target)
                    level5(s, agent, c)
                else:
                    level6(s, agent, c, a.instruction)
    except KeyboardInterrupt:
        c.add("操作员中止", False)
    except Exception as exc:
        c.add("异常", False, f"{type(exc).__name__}: {exc}")
    finally:
        try:
            if s.robot.base is not None:
                s.robot.base.stop()
        except Exception:
            pass
        if asm is not None:
            asm.close()  # 停心跳 / 监督线程（迭代 v37）
        s.close()
        try:
            s.robot.disconnect()
        except Exception:
            pass
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / f"{dt.date.today().isoformat()}_L{a.level}.json"
    out.write_text(
        json.dumps(
            {
                "level": a.level,
                "experiment": a.experiment,
                "ok": c.ok,
                "items": c.items,
                "time": dt.datetime.now().isoformat(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"== L{a.level} {'通过' if c.ok else '未通过'} → {out}")
    return 0 if c.ok else 1


if __name__ == "__main__":
    sys.exit(main())
