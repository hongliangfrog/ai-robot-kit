#!/usr/bin/env python3
"""运动学场景演示（无物理引擎）：脚本专家抓取放置，打印阶段切换与物体位置。"""

from __future__ import annotations

import _path
import numpy as np

from emb_apps.build import build_session
from emb_core.config import load_experiment
from emb_skills import ControlLoop


def main() -> int:
    cfg = load_experiment("sim_pick_place_expert", config_root=_path.CONFIGS)
    with build_session(cfg, _path.CONFIGS, with_policy=True, with_task=True) as s:
        s.robot.connect()
        scene = s.extras["scene"]
        trial = s.protocol.trials()[0]  # type: ignore[union-attr]
        s.task.reset(s.robot, np.random.default_rng(0), trial.condition.params)  # type: ignore[union-attr]
        t0 = s.clock.now_s()
        last = [None]

        def hook(obs, _):  # type: ignore[no-untyped-def]
            t = s.clock.now_s() - t0
            key = (s.policy.phase, scene.attached)  # type: ignore[union-attr]
            if key != last[0]:
                last[0] = key
                cube = scene.object_pose("cube")[:3, 3]
                print(
                    f"t={t:5.2f}s  阶段 {key[0]:<9} 夹持 {key[1] or '-':<5} 方块 {np.round(cube, 3)}"
                )
            return s.task.check(obs, t)  # type: ignore[union-attr]

        r = ControlLoop(s.robot, s.policy, s.safety, s.clock, s.loop).run(
            obs_hook=s.task.augment, step_hook=hook
        )  # type: ignore[arg-type,union-attr]
        print(
            f"\n结果：{r.status.value} / {r.reason}，{r.steps} 步，仿真 {r.duration_s:.1f} s，安全裁剪 {r.safety_clamped} 次"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
