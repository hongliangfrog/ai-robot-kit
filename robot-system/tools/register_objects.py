#!/usr/bin/env python3
"""物体注册（ADR-0021）：从若干视角的 RGB-D 观测学习物体原型，写入 `configs/perception/<名>.yaml`。

    source tools/env.sh
    $EMB_PY tools/register_objects.py --out configs/perception/living_room_objects.yaml

真机上的做法：把物体放在台面上，机器人从几个角度拍，操作员在界面上点选物体给出名字——这一步由人标注。
仿真里用分割图代替"人点选"：**只在注册时使用**，运行时检测完全基于像素（`RgbdObjectDetector`）。
视角：机器人在各工作地点附近按网格偏移 + 偏航扰动，并做光照随机化，让原型覆盖视角和光照变化。
场景中不在标签表里的候选（家电、杂物）作为"背景"样本，用来校准未知物体的距离阈值。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np
import yaml

from emb_apps.build import build_session
from emb_apps.humanoid import build_agent, reset_world
from emb_core.config import load_experiment, load_yaml
from emb_core.geometry import Transform
from emb_core.types import Pose2D
from emb_mapping.rgbd_detector import (
    ObjectCatalog,
    RgbdObjectDetector,
    features_distance_matrix,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", default="humanoid_living_room")
    ap.add_argument("--places", default="table,counter")
    ap.add_argument("--views", type=int, default=12, help="每个地点的视角数")
    ap.add_argument(
        "--out", default=str(ROOT / "configs" / "perception" / "living_room_objects.yaml")
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    configs = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=configs)
    nav_cfg = load_yaml(configs / "nav" / f"{cfg['nav']}.yaml")
    nav_cfg["map"]["export"] = None
    nav_cfg.setdefault("perception", {})["mode"] = "gt"  # 注册时还没有原型库
    rng = np.random.default_rng(a.seed)
    samples, background = [], []
    with build_session(cfg, configs, with_policy=False) as s:
        s.robot.connect()
        agent = build_agent(s, nav_cfg, configs)
        scene = s.extras["scene"]
        base = s.robot.base
        gt = agent.gt_detector  # 仅注册时使用
        det = RgbdObjectDetector(
            ObjectCatalog(), lambda: Transform.from_matrix(scene.T_world_camera("head_cam"))
        )
        for place in [p for p in a.places.split(",") if p]:
            p0 = agent.places[place]
            for k in range(a.views):
                reset_world(s, p0, seed=a.seed * 1000 + k)
                c, sn = math.cos(p0.yaw_rad), math.sin(p0.yaw_rad)
                back, side = rng.uniform(0.0, 0.25), rng.uniform(-0.2, 0.2)
                pose = Pose2D(
                    p0.x_m - c * back - sn * side,
                    p0.y_m - sn * back + c * side,
                    p0.yaw_rad + rng.uniform(-0.35, 0.35),
                )
                if not agent.planner.is_free(pose.x_m, pose.y_m):
                    pose = p0
                base.reset_pose(pose)
                s.clock.sleep_until_s(s.clock.now_s() + 0.3)
                frame = s.robot.read_observation().images["head"]
                truth = gt.detect(frame)
                for f, m, _box in det.candidates(frame):
                    best, iou = None, 0.0
                    for g in truth:
                        j = float((g.mask & m).sum() / max(1, (g.mask | m).sum()))
                        if j > iou:
                            best, iou = g, j
                    if best is not None and iou >= 0.4:
                        samples.append((best.label, f))
                    elif best is None or iou < 0.1:
                        background.append(f)
            print(f"{place}: 累计样本 {len(samples)}，背景 {len(background)}")
    cat = ObjectCatalog()
    cat.fit(samples)
    # 阈值校准：正样本到本类原型距离的 98 分位 与 背景到最近原型距离的 2 分位 之间取中点
    pos = [cat.distance(f, next(p for p in cat.prototypes if p.label == lab)) for lab, f in samples]
    neg = features_distance_matrix(cat, background).min(axis=1) if background else np.array([2.0])
    hi_pos, lo_neg = float(np.percentile(pos, 98)), float(np.percentile(neg, 2))
    cat.max_distance = (
        float(max(hi_pos * 1.1, (hi_pos + lo_neg) / 2)) if lo_neg > hi_pos else float(hi_pos * 1.1)
    )
    # 留出评估：用同一批样本的分类准确率（真正的泛化评估在 eval_humanoid 的像素感知条件中）
    correct = sum(cat.classify(f)[0] == lab for lab, f in samples)
    false_pos = sum(cat.classify(f)[0] != "unknown" for f in background)
    counts = {p.label: p.n for p in cat.prototypes}
    print(
        f"原型 {counts}，阈值 {cat.max_distance:.3f}（正样本 98% {hi_pos:.3f}，背景 2% {lo_neg:.3f}）"
    )
    print(f"训练集准确率 {correct}/{len(samples)}，背景误检 {false_pos}/{len(background)}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# 由 tools/register_objects.py 生成（ADR-0021）：RGB-D 像素检测器的物体原型。\n"
        f"# 样本 {len(samples)}，背景 {len(background)}；训练集准确率 {correct}/{len(samples)}，背景误检 {false_pos}/{len(background)}\n"
    )
    out.write_text(
        header + yaml.safe_dump(cat.to_dict(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
