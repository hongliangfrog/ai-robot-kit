#!/usr/bin/env python3
"""客餐厅 MuJoCo 场景实时可视化：打开 MuJoCo 窗口，脚本专家按评测条件循环抓取放置，速度与真实时间同步。

    source tools/env.sh && $EMB_PY demos/demo_mujoco_viewer.py [--trials 6] [--speed 1.0]

需要桌面显示（DISPLAY）。窗口用 GLFW 渲染，本脚本会覆盖 env.sh 中的 MUJOCO_GL=egl。
关闭窗口或 Ctrl+C 结束。鼠标：左键旋转、右键平移、滚轮缩放；双击物体可选中查看。
"""

from __future__ import annotations

import argparse
import os
import time

os.environ["MUJOCO_GL"] = "glfw"  # 必须在导入 mujoco 之前

import _path
import mujoco
import mujoco.viewer
import numpy as np

from emb_apps.build import build_session
from emb_core.config import load_experiment
from emb_skills import ControlLoop


class _ViewerClosed(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=6, help="连续演示的试验次数（按评测条件轮换）")
    ap.add_argument("--speed", type=float, default=1.0, help="播放速度倍率（1.0 为真实时间）")
    ap.add_argument("--no-cameras", action="store_true", help="不渲染机载相机（更流畅）")
    a = ap.parse_args()

    overrides = ["task.protocol.trials_per_condition=%d" % max(1, (a.trials + 2) // 3)]
    if a.no_cameras:
        overrides.append("robot.cameras={}")
    cfg = load_experiment("living_room_expert", config_root=_path.CONFIGS, overrides=overrides)

    with build_session(cfg, _path.CONFIGS, with_policy=True, with_task=True) as s:
        s.robot.connect()
        scene = s.extras["scene"]
        m, d = scene._sim.model, scene._sim.data
        trials = s.protocol.trials()[: a.trials]  # type: ignore[union-attr]

        with mujoco.viewer.launch_passive(m, d) as viewer:
            # 视角：从餐桌斜上方看机器人和碗
            viewer.cam.lookat[:] = [2.42, 8.68, 0.78]
            viewer.cam.distance = 0.9
            viewer.cam.azimuth = 200.0
            viewer.cam.elevation = -30.0

            ok = 0
            for k, trial in enumerate(trials, start=1):
                if not viewer.is_running():
                    break
                s.task.reset(s.robot, np.random.default_rng(trial.seed), trial.condition.params)  # type: ignore[union-attr]
                s.policy.reset()  # type: ignore[union-attr]
                viewer.sync()
                t_sim0, t_wall0 = s.clock.now_s(), time.perf_counter()

                def step_hook(obs, _n, _t0=t_sim0, _w0=t_wall0):  # type: ignore[no-untyped-def]
                    if not viewer.is_running():
                        raise _ViewerClosed
                    viewer.sync()
                    # 与真实时间同步：仿真比墙钟快就等一等
                    ahead = (s.clock.now_s() - _t0) / a.speed - (time.perf_counter() - _w0)
                    if ahead > 0:
                        time.sleep(ahead)
                    return s.task.check(obs, s.clock.now_s() - _t0)  # type: ignore[union-attr]

                loop = ControlLoop(s.robot, s.policy, s.safety, s.clock, s.loop)  # type: ignore[arg-type]
                try:
                    r = loop.run(obs_hook=s.task.augment, step_hook=step_hook)  # type: ignore[union-attr]
                except _ViewerClosed:
                    break
                ok += r.status.value == "succeeded"
                cube, bowl = scene.object_pose("cube")[:3, 3], scene.object_pose("bowl")[:3, 3]
                print(
                    f"[{k}/{len(trials)}] {trial.condition.name:<12} {r.status.value} / {r.reason}  "
                    f"用时 {r.duration_s:.1f} s  方块离碗心 {np.linalg.norm(cube[:2] - bowl[:2]) * 100:.1f} cm"
                )
                # 停一秒看结果
                t_end = time.perf_counter() + 1.0
                while viewer.is_running() and time.perf_counter() < t_end:
                    viewer.sync()
                    time.sleep(0.02)
            print(f"完成 {ok} 次成功。关闭窗口退出。")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
