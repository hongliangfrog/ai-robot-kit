#!/usr/bin/env python3
"""场所建图与地点标注（ADR-0022）：实体机器人部署到新场所的第一步。

    # 1) 录制：键盘遥控底盘走遍场所（WASD 平移 / QE 转向 / 空格停 / X 结束），同时录 (里程计, 激光)
    emb-tool map_site record --experiment humanoid_real --out $EMB_DATA_DIR/maps/home_raw.npz

    # 2) 建图：离线处理录制（可反复调参），导出 ROS map_server 格式
    emb-tool map_site build --log $EMB_DATA_DIR/maps/home_raw.npz --out configs/maps/home.yaml

    # 3) 标地点：机器人开到地点（遥控或手推）→ 按键记录当前定位位姿为命名地点，写入 nav 配置
    emb-tool map_site places --experiment humanoid_real --nav configs/nav/home_real.yaml

仿真里同样可用（`--experiment humanoid_living_room`）：用仿真激光建图，可与"完美地图"对比建图误差。
（`emb-tool` 即 `python tools/<脚本>.py`）
"""

from __future__ import annotations

import argparse
import math
import select
import sys
import termios
import time
import tty
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np
import yaml

from emb_core.config import load_experiment
from emb_core.types import BaseVelocity, Pose2D
from emb_mapping.grid_mapper import MapperConfig, build_map_from_log

KEYS = {
    "w": (1, 0, 0),
    "s": (-1, 0, 0),
    "a": (0, 1, 0),
    "d": (0, -1, 0),
    "q": (0, 0, 1),
    "e": (0, 0, -1),
}


def _key(timeout: float) -> str:
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1).lower() if r else ""


def _session(experiment: str):  # type: ignore[no-untyped-def]
    from emb_apps.build import build_session

    configs = ROOT / "configs"
    cfg = load_experiment(experiment, config_root=configs)
    return build_session(cfg, configs, with_policy=False), cfg


def cmd_record(a: argparse.Namespace) -> int:
    s, _ = _session(a.experiment)
    s.robot.connect()
    lidar = s.robot.lidar
    base = s.robot.base
    if lidar is None or base is None:
        print("需要底盘和激光雷达（robot.base / robot.lidar）", file=sys.stderr)
        return 2
    odoms, angs, rngs = [], None, []
    v, w = float(a.speed), float(a.turn)
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    print("WASD 平移 / QE 转向 / 空格停 / X 结束保存", flush=True)
    cmd = (0, 0, 0)
    last = time.monotonic()
    try:
        while True:
            k = _key(0.05)
            if k == "x":
                break
            if k == " ":
                cmd = (0, 0, 0)
            elif k in KEYS:
                cmd = KEYS[k]
            now = s.clock.now_s()
            base.send_velocity(BaseVelocity(cmd[0] * v, cmd[1] * v, cmd[2] * w, now))
            if s.is_sim:
                s.clock.sleep_until_s(now + 0.05)
            if time.monotonic() - last >= 1.0 / a.hz or s.is_sim:
                last = time.monotonic()
                st = base.read_state()
                an, rn = lidar.read()
                angs = an
                odoms.append((st.pose.x_m, st.pose.y_m, st.pose.yaw_rad))
                rngs.append(rn)
                print(
                    f"\r帧 {len(odoms):5d}  里程计 ({st.pose.x_m:6.2f}, {st.pose.y_m:6.2f}, "
                    f"{math.degrees(st.pose.yaw_rad):6.1f}°)",
                    end="",
                    flush=True,
                )
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        base.stop()
        s.close()
        s.robot.disconnect()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, odom=np.asarray(odoms), angles=np.asarray(angs), ranges=np.asarray(rngs)
    )
    print(f"\n已保存 {len(odoms)} 帧 → {out}")
    return 0


def cmd_build(a: argparse.Namespace) -> int:
    d = np.load(a.log)
    odom, angles, ranges = d["odom"], d["angles"], d["ranges"]
    frames = [(Pose2D(*map(float, o)), angles, r) for o, r in zip(odom, ranges, strict=True)]
    xs, ys = odom[:, 0], odom[:, 1]
    pad = float(a.pad_m)
    cfg = MapperConfig(
        bounds_xy_m=(
            float(xs.min()) - pad,
            float(ys.min()) - pad,
            float(xs.max()) + pad,
            float(ys.max()) + pad,
        ),
        resolution_m=float(a.resolution),
        max_range_m=float(a.max_range),
    )
    t0 = time.perf_counter()
    m = build_map_from_log(frames, cfg)
    g = m.save(a.out)
    free = 1.0 - float(g.grid.mean())
    print(
        f"建图完成：{len(frames)} 帧，关键帧 {m.scans}，扫描匹配校正 {m.corrections} 次，"
        f"地图 {g.shape[1]}×{g.shape[0]}（空闲 {free:.0%}），用时 {time.perf_counter() - t0:.1f} s → {a.out}"
    )
    traj = Path(a.out).with_suffix(".trajectory.txt")
    np.savetxt(traj, np.asarray(m.trajectory), fmt="%.4f", header="x y yaw（建图时的地图系轨迹）")
    return 0


def cmd_places(a: argparse.Namespace) -> int:
    from emb_apps.humanoid import build_agent, start_on_robot

    s, _cfg = _session(a.experiment)
    nav_path = Path(a.nav)
    nav = yaml.safe_load(nav_path.read_text(encoding="utf-8"))
    s.robot.connect()
    agent = build_agent(s, nav, ROOT / "configs")
    if not start_on_robot(agent):
        print("重定位失败：把机器人放到已知地点后重试（或先用 --initial x,y,yaw）", file=sys.stderr)
    places = dict(nav.get("places") or {})
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    print("WASD/QE 遥控，P 记录当前位姿为地点（随后输入名字），X 保存退出", flush=True)
    try:
        cmd = (0, 0, 0)
        while True:
            k = _key(0.05)
            if k == "x":
                break
            if k == " ":
                cmd = (0, 0, 0)
            elif k in KEYS:
                cmd = KEYS[k]
            elif k == "p":
                s.robot.base.stop()
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
                p = agent.navigator.pose()
                name = input(
                    f"\n当前位姿 ({p.x_m:.2f}, {p.y_m:.2f}, {math.degrees(p.yaw_rad):.0f}°)，地点名："
                ).strip()
                if name:
                    places[name] = {
                        "x_m": round(p.x_m, 3),
                        "y_m": round(p.y_m, 3),
                        "yaw_rad": round(p.yaw_rad, 4),
                    }
                    print(f"已记录 {name}")
                tty.setcbreak(sys.stdin.fileno())
                continue
            now = s.clock.now_s()
            s.robot.base.send_velocity(BaseVelocity(cmd[0] * 0.2, cmd[1] * 0.2, cmd[2] * 0.6, now))
            if s.is_sim:
                s.clock.sleep_until_s(now + 0.05)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        s.robot.base.stop()
        s.close()
        s.robot.disconnect()
    nav["places"] = places
    nav_path.write_text(yaml.safe_dump(nav, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"已写入 {len(places)} 个地点 → {nav_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record")
    p.add_argument("--experiment", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--speed", type=float, default=0.2)
    p.add_argument("--turn", type=float, default=0.6)
    p.add_argument("--hz", type=float, default=10.0)
    p.set_defaults(func=cmd_record)
    p = sub.add_parser("build")
    p.add_argument("--log", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--resolution", type=float, default=0.05)
    p.add_argument("--max-range", type=float, default=6.0)
    p.add_argument("--pad-m", type=float, default=6.0)
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("places")
    p.add_argument("--experiment", required=True)
    p.add_argument("--nav", required=True)
    p.set_defaults(func=cmd_places)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
