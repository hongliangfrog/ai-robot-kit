#!/usr/bin/env python3
"""离线 2D SLAM（SLAM 方案 S12）：录制的激光 + 里程计（+ IMU）→ 关键帧轨迹、回环、全局地图、评测。

    python tools/slam_offline.py --log scans.jsonl --out outputs/slam_run [--gt gt.tum] [--bounds -5,-5,15,15]

输入 JSONL，每行一种消息（按时间排序；缺的字段可以省略）：
    {"kind": "scan", "t": 12.3, "angles": [...], "ranges": [...], "odom": [x, y, theta]}
    {"kind": "imu",  "t": 12.31, "gyro_z": 0.01, "acc": [ax, ay]}
输出：`trajectory.tum`（关键帧）、`map.yaml/.pgm`、`summary.json`（关键帧数、回环、被剔除的回环、ICP 失败、
地图清晰度；有真值时附 ATE / RPE）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))

import numpy as np


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt", default="", help="真值轨迹（TUM），用于 ATE / RPE")
    ap.add_argument("--bounds", default="", help="地图范围 xmin,ymin,xmax,ymax（默认按轨迹 ± 8 m）")
    ap.add_argument("--resolution", type=float, default=0.05)
    a = ap.parse_args(argv)

    from emb_core.geometry import Transform
    from emb_mapping.slam2d import SlamSession, map_sharpness
    from emb_mapping.trajectory import (
        associate,
        ate,
        read_tum,
        rpe,
        trajectory_from_transforms,
        write_tum,
    )

    s = SlamSession()
    last_imu_t: float | None = None
    n_scans = 0
    for line in Path(a.log).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = json.loads(line)
        if m.get("kind") == "imu":
            t = float(m["t"])
            if last_imu_t is not None:
                s.add_imu(
                    float(m["gyro_z"]), np.asarray(m.get("acc", [0.0, 0.0]), float), t - last_imu_t
                )
            last_imu_t = t
        elif m.get("kind") == "scan":
            s.add_scan(
                float(m["t"]),
                np.asarray(m.get("odom", [0.0, 0.0, 0.0]), float),
                np.asarray(m["angles"], float),
                np.asarray(m["ranges"], float),
            )
            n_scans += 1
    s.finish()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stamps, poses = s.trajectory()
    tfs = [
        Transform.from_xyz_rpy((float(x), float(y), 0.0), (0.0, 0.0, float(th)))
        for x, y, th in poses
    ]
    traj = trajectory_from_transforms(list(stamps), tfs)
    write_tum(out / "trajectory.tum", traj)
    if a.bounds:
        b = tuple(float(v) for v in a.bounds.split(","))
    else:
        b = (
            float(poses[:, 0].min()) - 8,
            float(poses[:, 1].min()) - 8,
            float(poses[:, 0].max()) + 8,
            float(poses[:, 1].max()) + 8,
        )
    grid = s.rebuild_map(b, a.resolution)  # type: ignore[arg-type]
    grid.save_pgm(out / "map.yaml")
    summary: dict[str, object] = {
        "scans": n_scans,
        "keyframes": len(s.kfs),
        "loop_edges": s.loop_edges,
        "rejected_loops": s.rejected_loops,
        "icp_failures": s.icp_failures,
        "map_sharpness": round(map_sharpness(grid), 4),
    }
    if a.gt:
        gt, est = associate(read_tum(a.gt), traj, max_diff_s=0.05)
        a_stats, _ = ate(gt, est, "se3")
        r_t, r_r = rpe(gt, est)
        summary["ate_rmse_m"] = a_stats.rmse
        summary["rpe_trans_rmse_m"] = r_t.rmse
        summary["rpe_rot_rmse_rad"] = r_r.rmse
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
