#!/usr/bin/env python3
"""给无硬件干跑生成地图（ADR-0030）：客餐厅仿真场景的静态几何 → ROS map_server 格式的 PGM + YAML。

    MUJOCO_GL=egl $EMB_PY tools/make_dryrun_map.py
    # → configs/maps/dryrun_living_room.{pgm,yaml}        导航地图（障碍物全高投影，与仿真评测相同）
    # → configs/maps/dryrun_living_room_lidar.{pgm,yaml}  激光平面（z = 0.25 ± 0.02 m）的障碍，假激光用它求交

干跑的 L4（激光重定位 + 导航）用这张地图：真机路径（`real_platform` 读 PGM 地图、`RPLidar` 驱动、扫描匹配定位、
导航器、底盘串口协议）全部照常运行，只有激光的"对面"是假的——`emb_hal.fakes.FakeRPLidarDriver` 在同一张地图上
按假底盘的位姿做光线求交。两张图分开，是因为 2D 激光只看到它所在高度的东西（桌腿，不是桌面）：
导航地图里的桌面投影相当于真机上"SLAM 地图 + 操作员画的禁行区"（`emb_mapping.zones`），假激光只看激光平面。
地图与仿真评测用的是同一份几何（`SimPlatform` 的"完美建图"），地点直接沿用
`configs/nav/living_room.yaml`。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))


def main(argv: list[str] | None = None) -> int:
    from emb_apps.build import build_session
    from emb_core.config import load_experiment, load_nav
    from emb_mapping.occupancy import Box2D, OccupancyGrid

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", default="single_arm_living_room")
    ap.add_argument("--out", default=str(ROOT / "configs" / "maps" / "dryrun_living_room.yaml"))
    ap.add_argument("--lidar-z-m", default=0.25, help="激光安装高度（硬件描述 base.lidar.z_m）")
    a = ap.parse_args(argv)
    configs = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=configs)
    nav = load_nav(configs, cfg["nav"])
    m = nav["map"]
    lz = float(a.lidar_z_m)
    with build_session(cfg, configs, with_policy=False) as s:
        scene = s.extras["scene"]
        bands = {"": m.get("z_band_m", [0.03, 1.6]), "_lidar": [lz - 0.02, lz + 0.02]}
        rects = {k: scene.static_footprints(v) for k, v in bands.items()}
    base = Path(a.out)
    base.parent.mkdir(parents=True, exist_ok=True)
    for suffix, rs in rects.items():
        grid = OccupancyGrid.from_boxes(
            [Box2D(*r) for r in rs], m["bounds_xy_m"], float(m.get("resolution_m", 0.05))
        )
        out = base.with_name(base.stem + suffix + ".yaml")
        grid.save_pgm(out)
        print(
            f"已写入 {out}（{grid.shape[1]}×{grid.shape[0]}，{grid.resolution_m} m/格，{len(rs)} 个障碍物）"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
