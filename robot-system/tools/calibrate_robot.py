#!/usr/bin/env python3
"""整机标定（ADR-0022）：上真机前把"机器人本体知识"从示例值换成实测值。

    PY=$EMB_PY
    # 1) 机械臂关节限位 + 负载系数：逐个关节手动推到两端（舵机卸力），记录读数，写回机器人配置
    $PY tools/calibrate_robot.py arm-limits --experiment humanoid_real --arm left --margin-rad 0.05

    # 2) 头部相机外参（底盘 → 相机）：地上放一个已知位置的 ChArUco / 棋盘格板（位置在底盘坐标系中量出），
    #    相机拍若干张 → solvePnP → T_chassis_cam
    $PY tools/calibrate_robot.py camera-extrinsics --experiment humanoid_real --board 7x5 --square-m 0.04 \\
        --board-pose 0.8,0,0,0,0,0 --frames 20

    # 3) 臂基座外参（底盘 → 臂基座）：手臂末端夹一个 ArUco 小方块，走若干个关节位形，
    #    相机观测标记 → 已知 T_chassis_cam 与正运动学 → 最小二乘求 T_chassis_arm
    $PY tools/calibrate_robot.py arm-extrinsics --experiment humanoid_real --arm left --poses 12 --marker-id 7

    # 4) 汇总写外参文件（schema_version 1），自检会记录其哈希
    $PY tools/calibrate_robot.py write --out configs/calib/wheeled_humanoid_extrinsics.yaml

每一步的中间结果写在 `configs/calib/_work/`，最后 `write` 合成一个外参文件。
验收指标：相机外参重投影 RMS < 1.0 px；臂基座外参残差 RMS < 5 mm。超标时脚本退出码 1，不写结果。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np

from emb_core.config import load_experiment

WORK = ROOT / "configs" / "calib" / "_work"


def _session(experiment: str) -> Any:
    from emb_apps.build import build_session

    cfg = load_experiment(experiment, config_root=ROOT / "configs")
    return build_session(cfg, ROOT / "configs", with_policy=False)


def _save_work(name: str, data: dict[str, Any]) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / f"{name}.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


# ---------------------------------------------------------------- 纯算法（有单元测试）


def rigid_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """最小二乘刚体变换 T 使 dst ≈ T·src（Kabsch），返回 (4×4, RMS 残差)。"""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError("至少需要 3 组对应点")
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cd - R @ cs
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    res = dst - (src @ R.T + t)
    return T, float(np.sqrt(np.mean(np.sum(res**2, axis=1))))


def limits_from_samples(samples: np.ndarray, margin_rad: float) -> tuple[list[float], list[float]]:
    """手动推到两端记录的关节角 → 内缩 margin 的软限位。"""
    s = np.asarray(samples, float)
    lo, hi = s.min(0) + margin_rad, s.max(0) - margin_rad
    if np.any(lo >= hi):
        raise ValueError("某些关节活动范围小于 2 × margin，检查是否漏推了某个关节")
    return [round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]


# ---------------------------------------------------------------- 1) 关节限位


def cmd_arm_limits(a: argparse.Namespace) -> int:
    import yaml

    s = _session(a.experiment)
    arm = s.robot.arms[a.arm]
    arm.connect()
    print(
        f"机械臂 {a.arm}：舵机应处于卸力状态。逐个关节缓慢推到两端，{a.seconds:.0f} s 后结束。",
        flush=True,
    )
    samples = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.seconds:
        samples.append(np.asarray(arm.read_state().position_rad))
        time.sleep(0.02)
    arm.disconnect()
    lo, hi = limits_from_samples(np.asarray(samples), a.margin_rad)
    print("lower_rad:", lo)
    print("upper_rad:", hi)
    _save_work(
        f"arm_limits_{a.arm}",
        {"lower_rad": lo, "upper_rad": hi, "samples": len(samples), "margin_rad": a.margin_rad},
    )
    if a.write:
        path = ROOT / "configs" / "robot" / f"{a.robot_config}.yaml"
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        doc["arms"][a.arm]["lower_rad"], doc["arms"][a.arm]["upper_rad"] = lo, hi
        path.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"已写回 {path}（注意：注释会丢失，提交前检查 diff）")
    return 0


# ---------------------------------------------------------------- 2) 相机外参


def _board_points(spec: str, square_m: float) -> tuple[tuple[int, int], np.ndarray]:
    cols, rows = (int(v) for v in spec.lower().split("x"))
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return (cols, rows), obj


def cmd_camera_extrinsics(a: argparse.Namespace) -> int:
    import cv2

    from emb_apps.platform import pose_to_matrix

    size, obj = _board_points(a.board, a.square_m)
    bx = [float(v) for v in a.board_pose.split(",")]
    T_ch_board = pose_to_matrix(bx[:3], bx[3:6])
    s = _session(a.experiment)
    cam = s.robot.cameras[a.camera]
    cam.connect()
    Ts, errs = [], []
    try:
        for _ in range(a.frames * 3):
            if len(Ts) >= a.frames:
                break
            f = cam.read()
            K = f.intrinsics
            if K is None:
                raise SystemExit("相机没有内参（先 tools/calibrate.py intrinsics）")
            gray = cv2.cvtColor(np.asarray(f.color), cv2.COLOR_RGB2GRAY)
            ok, corners = cv2.findChessboardCorners(gray, size)
            if not ok:
                time.sleep(0.1)
                continue
            corners = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3),
            )
            Km = np.array([[K.fx, 0, K.cx], [0, K.fy, K.cy], [0, 0, 1]])
            ok, rvec, tvec = cv2.solvePnP(obj, corners, Km, None)
            proj, _ = cv2.projectPoints(obj, rvec, tvec, Km, None)
            errs.append(
                float(
                    np.sqrt(
                        np.mean(np.sum((proj.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, axis=1))
                    )
                )
            )
            T_cam_board = np.eye(4)
            T_cam_board[:3, :3], _ = cv2.Rodrigues(rvec)
            T_cam_board[:3, 3] = tvec.ravel()
            Ts.append(T_ch_board @ np.linalg.inv(T_cam_board))
            time.sleep(0.1)
    finally:
        cam.disconnect()
    if len(Ts) < max(3, a.frames // 2):
        print(f"只检测到 {len(Ts)} 帧标定板，检查板子是否在视野内、光照是否足够", file=sys.stderr)
        return 1
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    U, _, Vt = np.linalg.svd(sum(T[:3, :3] for T in Ts))
    R = U @ Vt
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    rms = float(np.sqrt(np.mean(np.square(errs))))
    spread = float(np.max([np.linalg.norm(Ti[:3, 3] - t) for Ti in Ts]))
    print(
        f"T_chassis_{a.camera}: 平移 {np.round(t, 4)}；重投影 RMS {rms:.2f} px；帧间平移离散 {spread * 1000:.1f} mm"
    )
    if rms > 1.0 or spread > 0.01:
        print("未达验收（RMS < 1 px 且离散 < 10 mm），不保存", file=sys.stderr)
        return 1
    _save_work(
        f"camera_{a.camera}",
        {"frame": a.camera_frame, "matrix": T.tolist(), "rms_px": rms, "frames": len(Ts)},
    )
    return 0


# ---------------------------------------------------------------- 3) 臂基座外参


def cmd_arm_extrinsics(a: argparse.Namespace) -> int:
    import cv2

    from emb_core.kinematics import KinematicChain

    cam_work = WORK / f"camera_{a.camera}.json"
    if not cam_work.is_file():
        print("先完成 camera-extrinsics", file=sys.stderr)
        return 1
    T_ch_cam = np.asarray(json.loads(cam_work.read_text(encoding="utf-8"))["matrix"])
    chain = KinematicChain.from_yaml(ROOT / "configs" / "robot" / "chains" / f"{a.chain}.yaml")
    s = _session(a.experiment)
    arm, cam = s.robot.arms[a.arm], s.robot.cameras[a.camera]
    arm.connect()
    cam.connect()
    aruco = cv2.aruco
    detector = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_4X4_50))
    p_base, p_ch = [], []
    rng = np.random.default_rng(0)
    try:
        for k in range(a.poses):
            input(f"[{k + 1}/{a.poses}] 把手臂摆到一个新位形（标记朝向相机），回车采集……")
            q = np.asarray(arm.read_state().position_rad)[: chain.num_joints]
            f = cam.read()
            if f.depth_m is None or f.intrinsics is None:
                raise SystemExit("需要 RGB-D 相机")
            gray = cv2.cvtColor(np.asarray(f.color), cv2.COLOR_RGB2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is None or a.marker_id not in ids.ravel():
                print("  没看到标记，跳过")
                continue
            c = corners[list(ids.ravel()).index(a.marker_id)].reshape(-1, 2).mean(0)
            z = float(
                np.median(f.depth_m[int(c[1]) - 2 : int(c[1]) + 3, int(c[0]) - 2 : int(c[0]) + 3])
            )
            if z <= 0:
                print("  深度无效，跳过")
                continue
            K = f.intrinsics
            p_cam = np.array([(c[0] - K.cx) / K.fx * z, (c[1] - K.cy) / K.fy * z, z])
            p_ch.append((T_ch_cam @ np.append(p_cam, 1.0))[:3])
            p_base.append(chain.tcp_position_m(q) + np.asarray(a.marker_offset_m))
            _ = rng
    finally:
        arm.disconnect()
        cam.disconnect()
    if len(p_ch) < 6:
        print(f"有效样本 {len(p_ch)} < 6", file=sys.stderr)
        return 1
    T, rms = rigid_fit(np.asarray(p_base), np.asarray(p_ch))
    print(
        f"T_chassis_{a.arm}: 平移 {np.round(T[:3, 3], 4)}；残差 RMS {rms * 1000:.1f} mm（{len(p_ch)} 个样本）"
    )
    if rms > 0.005:
        print(
            "未达验收（残差 < 5 mm），不保存；检查标记偏移、深度质量、运动学链参数", file=sys.stderr
        )
        return 1
    _save_work(
        f"arm_{a.arm}", {"frame": a.arm, "matrix": T.tolist(), "rms_m": rms, "samples": len(p_ch)}
    )
    return 0


# ---------------------------------------------------------------- 4) 汇总


def cmd_write(a: argparse.Namespace) -> int:
    import datetime as dt

    from emb_apps.platform import save_extrinsics

    frames, meta = {}, {"method": "calibrate_robot", "date": dt.date.today().isoformat()}
    for p in sorted(WORK.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "matrix" in d:
            frames[d["frame"]] = np.asarray(d["matrix"])
            meta[d["frame"]] = {k: v for k, v in d.items() if k not in ("matrix", "frame")}
    need = set(a.require.split(","))
    missing = sorted(need - set(frames))
    if missing:
        print(f"缺少帧 {missing}，先完成对应的标定步骤", file=sys.stderr)
        return 1
    save_extrinsics(a.out, frames, meta)
    print(f"已写入 {a.out}：{sorted(frames)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("arm-limits")
    p.add_argument("--experiment", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--margin-rad", type=float, default=0.05)
    p.add_argument("--write", action="store_true", help="写回机器人配置")
    p.add_argument("--robot-config", default="wheeled_humanoid_real")
    p.set_defaults(func=cmd_arm_limits)
    p = sub.add_parser("camera-extrinsics")
    p.add_argument("--experiment", required=True)
    p.add_argument("--camera", default="head")
    p.add_argument("--camera-frame", default="head_cam")
    p.add_argument("--board", default="7x5")
    p.add_argument("--square-m", type=float, default=0.04)
    p.add_argument(
        "--board-pose",
        required=True,
        help="标定板原点在底盘系的位姿 x,y,z,roll,pitch,yaw（米 / 弧度）",
    )
    p.add_argument("--frames", type=int, default=20)
    p.set_defaults(func=cmd_camera_extrinsics)
    p = sub.add_parser("arm-extrinsics")
    p.add_argument("--experiment", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--camera", default="head")
    p.add_argument("--chain", default="so101_arm")
    p.add_argument("--poses", type=int, default=12)
    p.add_argument("--marker-id", type=int, default=7)
    p.add_argument(
        "--marker-offset-m",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.0],
        help="标记中心相对 TCP 的偏移（臂基座系近似）",
    )
    p.set_defaults(func=cmd_arm_extrinsics)
    p = sub.add_parser("write")
    p.add_argument("--out", required=True)
    p.add_argument("--require", default="left,right,head_cam")
    p.set_defaults(func=cmd_write)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
