#!/usr/bin/env python3
"""传感器标定（SLAM 方案 S9 ~ S11 / S1）。

python tools/calibrate_sensors.py allan --imu imu.csv --rate 200 --out allan.json
    # imu.csv：t, ax, ay, az, gx, gy, gz（静止采集 ≥ 1 小时）
python tools/calibrate_sensors.py imu-bias --imu imu.csv
python tools/calibrate_sensors.py cam-lidar --pairs pairs.json --out T_lidar_cam.json
    # pairs.json：{"camera": [[x,y,z], ...], "lidar": [[x,y,z], ...]}（标定板中心，≥ 3 个位置）
python tools/calibrate_sensors.py odom --segments segments.json
    # segments.json：{"odom": [[dist, dtheta], ...], "ref": [[dist, dtheta], ...]}
python tools/calibrate_sensors.py delay --a gyro.csv --b odom_yaw_rate.csv
    # 两列 t, value：同一物理量（航向角速度）的两个来源 → b 相对 a 的延迟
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


def _csv(path: str) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", comments="#", ndmin=2)


def _out(a: argparse.Namespace, obj: object) -> int:
    text = json.dumps(obj, ensure_ascii=False, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


def cmd_allan(a: argparse.Namespace) -> int:
    from emb_mapping.sensor_calibration import allan_deviation, allan_params

    d = _csv(a.imu)
    res = {}
    for k, col in (("ax", 1), ("ay", 2), ("az", 3), ("gx", 4), ("gy", 5), ("gz", 6)):
        t, s = allan_deviation(d[:, col], a.rate)
        res[k] = {**allan_params(t, s), "tau_s": t.tolist(), "sigma": s.tolist()}
    return _out(a, res)


def cmd_imu_bias(a: argparse.Namespace) -> int:
    from emb_mapping.sensor_calibration import imu_static_bias

    d = _csv(a.imu)
    return _out(a, imu_static_bias(d[:, 1:4], d[:, 4:7]))


def cmd_cam_lidar(a: argparse.Namespace) -> int:
    from emb_mapping.sensor_calibration import camera_lidar_extrinsic

    d = json.loads(Path(a.pairs).read_text(encoding="utf-8"))
    r = camera_lidar_extrinsic(np.asarray(d["camera"]), np.asarray(d["lidar"]))
    if float(r["rms_m"]) > a.max_rms:  # type: ignore[arg-type]
        print(
            f"✗ RMS {r['rms_m']:.4f} m > {a.max_rms}：检查对应点顺序或增加标定板位置",
            file=sys.stderr,
        )
    return _out(a, r)


def cmd_odom(a: argparse.Namespace) -> int:
    from emb_mapping.sensor_calibration import odom_scale

    d = json.loads(Path(a.segments).read_text(encoding="utf-8"))
    return _out(a, odom_scale(d["odom"], d["ref"]))


def cmd_delay(a: argparse.Namespace) -> int:
    from emb_mapping.time_sync import estimate_delay

    x, y = _csv(a.a), _csv(a.b)
    lag, corr = estimate_delay(x[:, 0], x[:, 1], y[:, 0], y[:, 1], a.max_lag)
    return _out(
        a,
        {
            "delay_s": lag,
            "correlation": corr,
            "note": "正值 = b 比 a 晚；把 b 流的 delay_s 设为该值",
        },
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", default="")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("allan")
    p.add_argument("--imu", required=True)
    p.add_argument("--rate", type=float, required=True)
    p.set_defaults(func=cmd_allan)
    p = sub.add_parser("imu-bias")
    p.add_argument("--imu", required=True)
    p.set_defaults(func=cmd_imu_bias)
    p = sub.add_parser("cam-lidar")
    p.add_argument("--pairs", required=True)
    p.add_argument("--max-rms", type=float, default=0.02)
    p.set_defaults(func=cmd_cam_lidar)
    p = sub.add_parser("odom")
    p.add_argument("--segments", required=True)
    p.set_defaults(func=cmd_odom)
    p = sub.add_parser("delay")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--max-lag", type=float, default=0.2)
    p.set_defaults(func=cmd_delay)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
