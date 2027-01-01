#!/usr/bin/env python3
"""标定工具（方案 6.4.2）。

子命令：

    # 相机内参：棋盘格图片目录（内角点 9x6，方格 25 mm）
    python3 tools/calibrate.py intrinsics --images calib_imgs/ --board 9x6 --square-m 0.025 \\
        --out configs/calib/cam_wrist_SN1234.yaml

    # 手眼标定（眼在手上）：每组数据 = 一张标定板图片 + 同一时刻的关节角（由正运动学得 T_base_gripper）
    python3 tools/calibrate.py handeye --samples handeye_samples.json --intrinsics configs/calib/cam_wrist_SN1234.yaml \\
        --chain so101_arm --board 9x6 --square-m 0.025 --out configs/calib/handeye_wrist_SN1234.yaml

    # 主从臂零位核对：同姿态下主从臂关节误差 < 2°
    python3 tools/calibrate.py leader-follower -e so101_teleop --samples 50 --max-deg 2.0

输出格式与 `emb_hal.opencv_camera.load_intrinsics` 一致，并写入验收指标（重投影误差等）。
**状态：未验证（需要 OpenCV；手眼标定与主从臂核对需要真机）。**
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

import numpy as np
import yaml

REPROJ_OK_PX = 0.5  # 方案 6.4.2 验收：重投影误差 < 0.5 像素


def _board(spec: str, square_m: float) -> tuple[tuple[int, int], np.ndarray]:
    cols, rows = (int(v) for v in spec.lower().split("x"))
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return (cols, rows), obj


def _find_corners(cv2: Any, img: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(gray, size, None)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    return np.asarray(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))


def cmd_intrinsics(a: argparse.Namespace) -> int:
    import cv2

    size, obj = _board(a.board, a.square_m)
    obj_pts, img_pts, shape = [], [], None
    files = sorted(
        p for p in Path(a.images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        shape = img.shape[1::-1]
        c = _find_corners(cv2, img, size)
        if c is not None:
            obj_pts.append(obj)
            img_pts.append(c)
    if len(img_pts) < 10:
        print(
            f"有效图片只有 {len(img_pts)} 张（至少 10 张，覆盖视野各处和不同倾角）", file=sys.stderr
        )
        return 1
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, shape, None, None)
    out = {
        "width": int(shape[0]),
        "height": int(shape[1]),
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "distortion": [float(v) for v in dist.reshape(-1)[:5]],
        "reprojection_error_px": float(rms),
        "images_used": len(img_pts),
        "accepted": bool(rms < REPROJ_OK_PX),
    }
    Path(a.out).write_text(
        yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(
        f"重投影误差 {rms:.3f} px（要求 < {REPROJ_OK_PX}）→ {'通过' if out['accepted'] else '不通过'}，写入 {a.out}"
    )
    return 0 if out["accepted"] else 1


def cmd_handeye(a: argparse.Namespace) -> int:
    import cv2

    from emb_core.kinematics import KinematicChain

    K_cfg = yaml.safe_load(Path(a.intrinsics).read_text(encoding="utf-8"))
    K = np.array(
        [[K_cfg["fx"], 0, K_cfg["cx"]], [0, K_cfg["fy"], K_cfg["cy"]], [0, 0, 1]], dtype=np.float64
    )
    dist = np.asarray(K_cfg.get("distortion", []), dtype=np.float64)
    chain = KinematicChain.from_yaml(ROOT / "configs" / "robot" / "chains" / f"{a.chain}.yaml")
    size, obj = _board(a.board, a.square_m)
    samples = json.loads(Path(a.samples).read_text(encoding="utf-8"))
    R_g2b, t_g2b, R_t2c, t_t2c = [], [], [], []
    for s in samples:
        img = cv2.imread(str(Path(a.samples).parent / s["image"]))
        c = None if img is None else _find_corners(cv2, img, size)
        if c is None:
            continue
        ok, rvec, tvec = cv2.solvePnP(obj, c, K, dist)
        if not ok:
            continue
        T = chain.forward(np.asarray(s["q_rad"])[: chain.num_joints])
        R_g2b.append(T.rotation)
        t_g2b.append(T.translation_m)
        R_t2c.append(cv2.Rodrigues(rvec)[0])
        t_t2c.append(tvec.reshape(3))
    if len(R_g2b) < 8:
        print(f"有效样本只有 {len(R_g2b)} 组（至少 8 组，姿态变化要大）", file=sys.stderr)
        return 1
    R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=cv2.CALIB_HAND_EYE_TSAI)
    # 验收：标定板在基座系中的位置应当不变；用各样本推算的板原点离散程度衡量（方案 6.4.2：< 5 mm）
    T_g_c = np.eye(4)
    T_g_c[:3, :3], T_g_c[:3, 3] = R, t.reshape(3)
    origins = []
    for Rg, tg, Rt, tt in zip(R_g2b, t_g2b, R_t2c, t_t2c, strict=True):
        T_b_g = np.eye(4)
        T_b_g[:3, :3], T_b_g[:3, 3] = Rg, tg
        T_c_t = np.eye(4)
        T_c_t[:3, :3], T_c_t[:3, 3] = Rt, tt
        origins.append((T_b_g @ T_g_c @ T_c_t)[:3, 3])
    spread = float(np.max(np.linalg.norm(np.asarray(origins) - np.mean(origins, axis=0), axis=1)))
    out = {
        "type": "eye_in_hand",
        "T_gripper_camera": T_g_c.tolist(),
        "samples_used": len(R_g2b),
        "board_origin_spread_m": spread,
        "accepted": bool(spread < a.max_spread_m),
    }
    Path(a.out).write_text(
        yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(
        f"标定板原点离散 {spread * 1e3:.1f} mm（要求 < {a.max_spread_m * 1e3:.0f} mm）→ 写入 {a.out}"
    )
    return 0 if out["accepted"] else 1


def cmd_leader_follower(a: argparse.Namespace) -> int:
    """主从臂零位核对：只读取，不下发任何指令。让操作者把主臂摆到与从臂相同姿态后运行。"""
    from emb_apps.build import build_session
    from emb_core.config import load_experiment

    cfg = load_experiment(a.experiment, config_root=ROOT / "configs")
    with build_session(cfg, ROOT / "configs", with_policy=True) as s:
        leader = getattr(s.policy, "leader", None)
        if leader is None:
            print("实验配置的策略不是主从臂遥操作", file=sys.stderr)
            return 1
        s.robot.connect()
        leader.connect()
        diffs = []
        for _ in range(a.samples):
            f = s.robot.arms["main"].read_state().position_rad
            ld = leader.read_state().position_rad
            diffs.append(np.degrees(np.abs(np.asarray(f) - np.asarray(ld))))
        leader.disconnect()
    worst = np.max(np.asarray(diffs), axis=0)
    names = s.robot.arms["main"].joint_names
    for n, d in zip(names, worst, strict=True):
        print(f"{n:>16}: {d:.2f}°")
    ok = bool(np.all(worst < a.max_deg))
    print(
        f"最大关节误差 {worst.max():.2f}°（要求 < {a.max_deg}°）→ {'通过' if ok else '不通过：重新标定零位'}"
    )
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("intrinsics")
    p.add_argument("--images", required=True)
    p.add_argument("--board", default="9x6")
    p.add_argument("--square-m", type=float, default=0.025)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_intrinsics)
    p = sub.add_parser("handeye")
    p.add_argument(
        "--samples", required=True, help='JSON 列表：[{"image": "001.png", "q_rad": [...]}, ...]'
    )
    p.add_argument("--intrinsics", required=True)
    p.add_argument("--chain", default="so101_arm")
    p.add_argument("--board", default="9x6")
    p.add_argument("--square-m", type=float, default=0.025)
    p.add_argument("--max-spread-m", type=float, default=0.005)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_handeye)
    p = sub.add_parser("leader-follower")
    p.add_argument("--experiment", "-e", default="so101_teleop")
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--max-deg", type=float, default=2.0)
    p.set_defaults(func=cmd_leader_follower)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
