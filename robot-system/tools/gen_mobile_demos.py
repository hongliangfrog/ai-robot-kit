#!/usr/bin/env python3
"""移动操作示教生成（ADR-0021，升级方案阶段 2.1）：导航到位后的抓取片段，作为学习型 `pick` 策略的训练数据。

    source tools/env.sh
    $EMB_PY tools/gen_mobile_demos.py --out $EMB_DATA_DIR/episodes/humanoid_pick_v1 --episodes 200

每条 episode：
1. 场景复位 + 域随机化（光照、摩擦）；方块在餐桌南沿随机摆放（±8 cm）；
2. 机器人直接放到餐桌停靠点附近，并加**停靠误差**（位置 ±`dock_noise_m`、偏航 ±`dock_noise_rad`），
   模拟真实导航的终点误差——学习策略必须对它鲁棒（方案 Q5）；
3. 感知（像素检测）→ 选臂 → 专家 IK 轨迹抓取，控制循环逐帧录制：两臂关节状态、实际下发的动作、头部相机图像；
4. 用本体感觉判定抓取成功（夹爪被物体挡住），写入 `success`；失败示教默认不进训练集（防泄漏划分时 excluded）。

元数据：`object_id`（物体）、`position_id`（方块偏移分桶：left / center / right）、`lighting`、`tags`（手臂、停靠误差），
可直接用 `emb data-check --split --unseen-positions right` 做划分，`tools/train_lerobot.py` 训练。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np

from emb_apps.build import build_session
from emb_apps.humanoid import build_agent, reset_agent
from emb_core.config import load_experiment, load_yaml
from emb_core.types import Pose2D
from emb_data.episode import EpisodeRecorder
from emb_data.schema import EpisodeMeta


def position_bucket(dx: float) -> str:
    return "left" if dx < -0.03 else "right" if dx > 0.03 else "center"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--object", default="cube")
    ap.add_argument("--place", default="table")
    ap.add_argument("--spread-m", type=float, default=0.08, help="物体沿桌沿的随机范围（±）")
    ap.add_argument("--dock-noise-m", type=float, default=0.04)
    ap.add_argument("--dock-noise-rad", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="hpick")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = ROOT / "configs"
    cfg = load_experiment("humanoid_living_room", config_root=configs)
    nav_cfg = load_yaml(configs / "nav" / f"{cfg['nav']}.yaml")
    nav_cfg["map"]["export"] = None
    scene_cfg = load_yaml(configs / "scenes" / "living_room_humanoid.yaml")
    ox, oy = scene_cfg["objects"][a.object]["pos_m"][:2]
    rng = np.random.default_rng(a.seed)
    stats = {"total": 0, "success": 0, "by_arm": {}, "by_position": {}}
    t0 = time.perf_counter()
    with build_session(cfg, configs, with_policy=False) as s:
        s.robot.connect()
        agent = build_agent(s, nav_cfg, configs)
        base = s.robot.base
        dock = agent.places[a.place]
        for k in range(a.episodes):
            dx = float(rng.uniform(-a.spread_m, a.spread_m))
            dy = float(rng.uniform(-0.015, 0.015))
            seed = a.seed * 100000 + k
            reset_agent(agent, dock, seed=seed, object_xy={a.object: (ox + dx, oy + dy)})
            # 停靠误差：真实位姿偏离名义停靠点，定位从名义位姿开始（和导航到达后的情况一致）
            ex, ey = rng.uniform(-a.dock_noise_m, a.dock_noise_m, size=2)
            eyaw = float(rng.uniform(-a.dock_noise_rad, a.dock_noise_rad))
            actual = Pose2D(dock.x_m + float(ex), dock.y_m + float(ey), dock.yaw_rad + eyaw)
            base.reset_pose(actual)
            if agent.localizer is not None:
                agent.localizer.set_pose(dock)
                agent.localizer.update(force=True)  # 激光校正到真实位姿附近
            s.clock.sleep_until_s(s.clock.now_s() + 0.3)
            rec = EpisodeRecorder(action_arms=tuple(s.robot.arms), cameras=("head",))
            agent.manip.record_hook = rec.record
            try:
                r = agent.pick(a.object)
            finally:
                agent.manip.record_hook = None
            if rec.num_frames == 0:
                print(f"[{k + 1}/{a.episodes}] 未执行（{r.reason}），跳过", flush=True)
                continue
            arm = str(r.info.get("arm", "-"))
            meta = EpisodeMeta(
                episode_id=f"{a.prefix}_{k:05d}",
                task=f"pick up the {a.object}",
                robot="wheeled_humanoid_sim",
                fps=float(s.loop.control_hz),
                num_frames=0,
                success=bool(r.ok),
                object_id=a.object,
                position_id=position_bucket(dx),
                lighting="sim_random",
                scene="living_room_humanoid",
                state_keys=tuple(s.robot.arms),
                action_names=tuple(s.robot.action_names),
                cameras=("head",),
                notes=json.dumps(
                    {
                        "dock_error_m": [float(ex), float(ey)],
                        "dock_error_rad": eyaw,
                        "object_offset_m": [dx, dy],
                        "reason": r.reason,
                    },
                    ensure_ascii=False,
                ),
                tags=(f"arm:{arm}", "expert:ik", "mobile"),
            )
            rec.save(out, meta)
            stats["total"] += 1
            stats["success"] += int(r.ok)
            stats["by_arm"][arm] = stats["by_arm"].get(arm, 0) + 1
            b = position_bucket(dx)
            stats["by_position"][b] = stats["by_position"].get(b, 0) + 1
            print(
                f"[{k + 1}/{a.episodes}] {meta.episode_id} {'成功' if r.ok else '失败'} 手臂 {arm} "
                f"停靠误差 {math.hypot(ex, ey) * 100:.1f} cm / {math.degrees(eyaw):.1f}° 帧 {rec.num_frames}",
                flush=True,
            )
    stats["wall_s"] = round(time.perf_counter() - t0, 1)
    (out / "generation_report.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
