#!/usr/bin/env python3
"""SLAM 与多传感器工具（docs/history/slam-sensors-plan.md）。

    python tools/slam_tool.py simulate --out outputs/slam_sim [--seed 0]     # 合成数据（真值 + 里程计 + 激光 + IMU）
    python tools/slam_tool.py slam --data outputs/slam_sim                   # 图优化 SLAM → 地图 + 轨迹 + ATE
    python tools/slam_tool.py localize --data outputs/slam_sim --map outputs/slam_sim/map.yaml   # 粒子滤波全局定位
    python tools/slam_tool.py calib-imu --data outputs/slam_sim              # 陀螺零偏（静止段）
    python tools/slam_tool.py eval --gt a.txt --est b.txt                    # 同 emb slam-eval（TUM 格式）

数据目录格式（`simulate` 生成，真机录制按同格式导出）：`truth.npy`（N×3）、`odom.npy`（N×3）、
`scans.npz`（angles, ranges[N×B]）、`imu.npz`（gyro, acc, dt）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))

from emb_core.types import Pose2D


def _poses(a: np.ndarray) -> list[Pose2D]:
    return [Pose2D(float(x), float(y), float(t)) for x, y, t in a]


def _arr(ps: list[Pose2D]) -> np.ndarray:
    return np.array([[p.x_m, p.y_m, p.yaw_rad] for p in ps])


def _ate(truth: np.ndarray, est: np.ndarray) -> float:
    from emb_mapping.trajectory import umeyama

    T, _ = umeyama(
        np.column_stack([est[:, :2], np.zeros(len(est))]),
        np.column_stack([truth[:, :2], np.zeros(len(truth))]),
    )
    al = np.column_stack([est[:, :2], np.zeros(len(est))]) @ T[:3, :3].T + T[:3, 3]
    return float(np.sqrt(np.mean(np.sum((al[:, :2] - truth[:, :2]) ** 2, axis=1))))


def cmd_simulate(a: argparse.Namespace) -> int:
    from emb_mapping import sim_sensors as ss

    rng = np.random.default_rng(a.seed)
    w = ss.World.rooms()
    truth = ss.trajectory_loop(a.steps)
    odom = ss.odometry(truth, a.odom_noise, a.odom_noise / 2, rng)
    angles = None
    ranges = []
    for p in truth:
        angles, r = ss.scan(w, p, a.beams, 0.01, 0.01, rng)
        ranges.append(r)
    gyro, acc = ss.imu(truth, a.dt, rng=rng)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "truth.npy", _arr(truth))
    np.save(out / "odom.npy", _arr(odom))
    np.savez_compressed(out / "scans.npz", angles=angles, ranges=np.array(ranges))
    np.savez_compressed(out / "imu.npz", gyro=gyro, acc=acc, dt=a.dt)
    print(f"已生成 {len(truth)} 帧 → {out}")
    return 0


def cmd_slam(a: argparse.Namespace) -> int:
    from emb_mapping.graph_slam import GraphSlam

    d = Path(a.data)
    truth = np.load(d / "truth.npy")
    odom = _poses(np.load(d / "odom.npy"))
    sc = np.load(d / "scans.npz")
    slam = GraphSlam(initial_pose=Pose2D(*truth[0]))
    kf_idx = []
    for i, (o, r) in enumerate(zip(odom, sc["ranges"])):
        if slam.add_scan(o, sc["angles"], r):
            kf_idx.append(i)
    slam.optimize()
    est = _arr(slam.trajectory())
    odo = np.load(d / "odom.npy")[kf_idx]
    res = {
        "keyframes": len(kf_idx),
        "loops": slam.loop_edges,
        "degenerate_frames": slam.degenerate_frames,
        "ate_slam_m": round(_ate(truth[kf_idx], est), 4),
        "ate_odom_m": round(_ate(truth[kf_idx], odo), 4),
    }
    grid = slam.build_map()
    grid.save_pgm(d / "map.yaml")
    np.save(d / "slam_traj.npy", est)
    (d / "slam_graph.json").write_text(json.dumps(slam.to_dict()), encoding="utf-8")
    (d / "slam_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res["ate_slam_m"] <= max(res["ate_odom_m"], 0.1) else 1


def cmd_localize(a: argparse.Namespace) -> int:
    from emb_mapping.mcl import McConfig, ParticleFilter
    from emb_mapping.occupancy import OccupancyGrid

    d = Path(a.data)
    truth = np.load(d / "truth.npy")
    odom = _poses(np.load(d / "odom.npy"))
    sc = np.load(d / "scans.npz")
    pf = ParticleFilter(OccupancyGrid.from_pgm(a.map), McConfig(particles=a.particles), seed=a.seed)
    start = a.start
    conv_at = None
    for i in range(start, len(odom)):
        if i > start:
            pf.motion(odom[i - 1], odom[i])
        pf.observe(sc["angles"], sc["ranges"][i])
        est, _, conv = pf.estimate()
        if conv and conv_at is None:
            conv_at = i
    est, cov, conv = pf.estimate()
    t = truth[-1]
    err = math.hypot(est.x_m - t[0], est.y_m - t[1])
    res = {
        "converged": bool(conv),
        "converged_after_frames": None if conv_at is None else conv_at - start,
        "final_error_m": round(err, 3),
        "final_std_m": round(math.sqrt(max(cov[0, 0], cov[1, 1])), 3),
    }
    print(json.dumps(res, indent=1))
    return 0 if conv and err < 0.3 else 1


def cmd_calib_imu(a: argparse.Namespace) -> int:
    from emb_mapping.imu import calibrate_static, detect_static

    im = np.load(Path(a.data) / "imu.npz")
    static = detect_static(im["gyro"], im["acc"], window=a.window)
    if static.sum() < 20:
        print("静止段太短：开机后保持不动 3 秒再采集", file=sys.stderr)
        return 1
    cal = calibrate_static(im["gyro"][static], im["acc"][static])
    print(
        json.dumps(
            {
                "gyro_bias_rad_s": cal.gyro_bias.tolist(),
                "gravity_dir": cal.gravity_dir.round(4).tolist(),
                "acc_scale": round(cal.acc_scale, 4),
                "static_samples": cal.samples,
            },
            indent=1,
        )
    )
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from emb_mapping.trajectory import associate, evaluate, read_tum

    gt, est = associate(read_tum(a.gt), read_tum(a.est))
    print(json.dumps(evaluate(gt, est).to_dict(), indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("simulate")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--beams", type=int, default=360)
    p.add_argument("--odom-noise", type=float, default=0.03)
    p.add_argument("--dt", type=float, default=0.1)
    p.set_defaults(func=cmd_simulate)
    p = sub.add_parser("slam")
    p.add_argument("--data", required=True)
    p.set_defaults(func=cmd_slam)
    p = sub.add_parser("localize")
    p.add_argument("--data", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--particles", type=int, default=2000)
    p.add_argument("--start", type=int, default=100, help="从第几帧开始（模拟开机不知道位置）")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_localize)
    p = sub.add_parser("calib-imu")
    p.add_argument("--data", required=True)
    p.add_argument("--window", type=int, default=30)
    p.set_defaults(func=cmd_calib_imu)
    p = sub.add_parser("eval")
    p.add_argument("--gt", required=True)
    p.add_argument("--est", required=True)
    p.set_defaults(func=cmd_eval)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
