#!/usr/bin/env python3
"""轮式双臂人形机器人：客餐厅自主导航 + 干活（ADR-0020）。

    source tools/env.sh
    $EMB_PY demos/demo_humanoid_living_room.py                 # 无界面，打印过程
    $EMB_PY demos/demo_humanoid_living_room.py --viewer        # 打开 MuJoCo 窗口实时观看
    $EMB_PY demos/demo_humanoid_living_room.py "把红色方块放到碗里"

流程（v2，ADR-0021）：从客厅出发 → 规划器把指令拆成 navigate_to / pick / place → 编译成带恢复的行为树 →
导航（A* + 纯追踪 + 激光防撞 + 行人退让）、定位（里程计 + 激光扫描匹配）→
到位后头部 RGB-D **像素检测**（支撑面 + 聚类 + 外观原型）→ 语义地图 → 选近的手臂抓取（空抓 → 重新感知重试）→
带着物体导航（掉落检测 → 回去重新拿）→ 放置 → 回到待命点；电量低时中断回充、再从断点继续。
技能只使用感知得到的语义地图；仿真真值只用于最后判定任务是否完成。

    --pedestrian   加一个来回走的行人        --soc 0.2015   低电量开工（途中回充）
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_VIEWER = "--viewer" in sys.argv
os.environ["MUJOCO_GL"] = "glfw" if _VIEWER else os.environ.get("MUJOCO_GL", "egl")

import _path
import numpy as np

from emb_apps.build import build_session
from emb_apps.humanoid import attach_telemetry, build_agent, reset_agent, task_success
from emb_apps.mission import MissionAgent
from emb_core.config import load_experiment, load_yaml


class _Closed(Exception):
    pass


def _attach_viewer(session, speed: float):  # type: ignore[no-untyped-def]
    """把 MuJoCo 被动窗口挂到物理步进上：每推进 1/30 s 同步一次画面，并与真实时间对齐。"""
    import mujoco.viewer

    sim = session.extras["scene"].sim
    viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    viewer.cam.lookat[:] = [1.95, 5.4, 0.6]
    viewer.cam.distance = 7.5
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = -55.0
    state = {"sim0": sim.data.time, "wall0": time.perf_counter(), "last": -1.0}

    def hook(d):  # type: ignore[no-untyped-def]
        if d.time - state["last"] < 1.0 / 30.0:
            return
        state["last"] = d.time
        if not viewer.is_running():
            raise _Closed
        viewer.sync()
        ahead = (d.time - state["sim0"]) / speed - (time.perf_counter() - state["wall0"])
        if ahead > 0:
            time.sleep(ahead)

    sim.pre_step.append(hook)
    return viewer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "instructions", nargs="*", default=["把红色方块放到碗里", "把杯子放到柜台上", "回家"]
    )
    ap.add_argument(
        "--viewer", action="store_true", help="打开 MuJoCo 窗口实时观看（需要桌面显示）"
    )
    ap.add_argument("--speed", type=float, default=1.0, help="窗口播放速度倍率")
    ap.add_argument("--seed", type=int, default=None, help="场景域随机化种子（光照、摩擦）")
    ap.add_argument("--pedestrian", action="store_true", help="加一个在通道里来回走的行人")
    ap.add_argument("--soc", type=float, default=1.0, help="初始电量（< 0.2 时途中会回充）")
    ap.add_argument(
        "--resume-soc",
        type=float,
        default=0.3,
        help="回充到多少电量后继续干活（演示用 0.3，充电约 100 s）",
    )
    a = ap.parse_args()

    cfg = load_experiment("humanoid_living_room", config_root=_path.CONFIGS)
    nav_cfg = load_yaml(_path.CONFIGS / "nav" / f"{cfg['nav']}.yaml")
    t0 = time.perf_counter()
    with build_session(cfg, _path.CONFIGS, with_policy=False) as s:
        s.robot.connect()
        agent = build_agent(s, nav_cfg, _path.CONFIGS)
        reset_agent(agent, agent.places["home"], seed=a.seed, soc=a.soc)
        if a.pedestrian:
            # 行人在客厅—餐厅通道来回横穿（动态障碍）
            agent.pedestrians["person1"].walk([(1.0, 5.2), (3.0, 5.2)], speed_m_s=0.6, loop=True)
        mission = MissionAgent(agent, agent.battery, resume_soc=a.resume_soc)
        tele_path = _path.OUT / "humanoid_telemetry.jsonl"
        tele_path.unlink(missing_ok=True)
        attach_telemetry(agent, tele_path)
        g = agent.planner.base
        print(
            f"组装 {time.perf_counter() - t0:.2f} s；地图 {g.shape[1]}×{g.shape[0]}（{g.resolution_m} m/格），"
            f"已导出 {nav_cfg['map'].get('export')}"
        )
        viewer = _attach_viewer(s, a.speed) if a.viewer else None
        # 窗口启动后再复位一次世界与智能体状态（窗口初始化会同步物理数据，复位必须在它之后）
        reset_agent(agent, agent.places["home"], seed=a.seed, soc=a.soc)
        if a.pedestrian:
            agent.pedestrians["person1"].walk([(1.0, 5.2), (3.0, 5.2)], speed_m_s=0.6, loop=True)
        scene = s.extras["scene"]
        checks = {"cube": "bowl"}
        n_log = 0
        try:
            for text in a.instructions:
                t_sim, t_wall = s.clock.now_s(), time.perf_counter()
                res = mission.run(text)
                for line in agent.log[n_log:]:
                    print(line)
                n_log = len(agent.log)
                print(
                    f"  仿真 {s.clock.now_s() - t_sim:.1f} s，墙钟 {time.perf_counter() - t_wall:.1f} s\n"
                )
                if not res.success:
                    break
        except _Closed:
            print("窗口已关闭")
            return 0
        s.clock.sleep_until_s(s.clock.now_s() + 1.0)
        for obj, target in checks.items():
            p, t = scene.object_pose(obj)[:3, 3], scene.object_pose(target)[:3, 3]
            ok = task_success(s, obj, target)
            print(
                f"判定（真值）：{obj} → {target}：{'成功' if ok else '失败'}，"
                f"水平误差 {np.linalg.norm(p[:2] - t[:2]) * 100:.1f} cm"
            )
        cup = scene.object_pose("cup")[:3, 3]
        on_counter = 0.0 < cup[0] < 0.6 and 6.45 < cup[1] < 8.9 and cup[2] > 0.9
        print(
            f"判定（真值）：cup → counter：{'成功' if on_counter else '失败'}，位置 {np.round(cup, 3)}"
        )
        if viewer is not None:
            print("完成。关闭窗口退出。")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
