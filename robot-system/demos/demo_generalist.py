#!/usr/bin/env python3
"""通用能力演示（ADR-0023）：未注册物体 + 自由说法 + 追问，打开 MuJoCo 窗口实时观看。

    python demos/demo_generalist.py --viewer                 # 默认演示脚本（6 条指令）
    python demos/demo_generalist.py --viewer "把绿色的杯子放到书桌上"   # 自己的指令
    python demos/demo_generalist.py --viewer --interactive   # 在终端里一条条输入

场景：客餐厅；餐桌上有红方块、绿杯子（已注册）和黄方块、红杯子（未注册），柜台上有蓝碗和橙罐子，
书桌上有紫盒子。机器人开机先巡视三张台面建立世界模型，然后按指令干活；有歧义时在终端追问（演示脚本自动回答）。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_VIEWER = "--viewer" in sys.argv
os.environ["MUJOCO_GL"] = "glfw" if _VIEWER else os.environ.get("MUJOCO_GL", "egl")

import _path
from demo_humanoid_living_room import _attach_viewer, _Closed

from emb_apps.build import build_session
from emb_apps.generalist import build_generalist, reset_generalist
from emb_apps.humanoid import build_agent, reset_agent
from emb_core.config import load_experiment, load_yaml

# (指令, 追问时自动选择包含该文字的选项, 说明)
SCRIPT = [
    ("帮我把那个红色的小方块扔到碗里去", "", '口语说法（礼貌词、"扔"、"去"）'),
    ("把黄色的方块放到柜台上", "", "没注册过的物体，按颜色指代"),
    ("把红色的东西放到柜台上", "中等", '餐桌上有两个红色的东西 → 追问，回答"中等的那个"'),
    ("把书桌上那个紫色的东西拿到餐桌上", "", "没注册过的物体，跨台面搬运"),
    ("把橙色的罐子放进碗里", "", "没注册过的物体，放进容器"),
    ("回家", "", ""),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("instructions", nargs="*", help="自定义指令（不给则跑演示脚本）")
    ap.add_argument(
        "--viewer", action="store_true", help="打开 MuJoCo 窗口实时观看（需要桌面显示）"
    )
    ap.add_argument("--speed", type=float, default=1.5, help="窗口播放速度倍率")
    ap.add_argument("--interactive", action="store_true", help="在终端里一条条输入指令")
    a = ap.parse_args()

    cfg = load_experiment("humanoid_general", config_root=_path.CONFIGS)
    nav = load_yaml(_path.CONFIGS / "nav" / f"{cfg['nav']}.yaml")
    with build_session(cfg, _path.CONFIGS, with_policy=False) as s:
        s.robot.connect()
        agent = build_agent(s, nav, _path.CONFIGS)
        g = build_generalist(agent, nav, _path.CONFIGS)
        viewer = _attach_viewer(s, a.speed) if a.viewer else None
        reset_agent(agent, agent.places["home"])  # 窗口启动后复位（窗口会同步未复位的物理数据）
        reset_generalist(g)
        n = 0

        def flush() -> None:
            nonlocal n
            for line in agent.log[n:]:
                print("   " + line, flush=True)
            n = len(agent.log)

        try:
            print("\n== 开机巡视：看看每张台面上有什么 ==", flush=True)
            for sid in ("table", "counter", "desk"):
                g.look_at(sid)
                flush()
            print("\n机器人记得的东西：", flush=True)
            for o in g.snapshot():
                print(f"   {o['id']:>7}  {o['description']}", flush=True)

            items = (
                [(t, "", "") for t in a.instructions]
                if a.instructions
                else ([] if a.interactive else SCRIPT)
            )
            if a.interactive:
                items = iter(lambda: (input("\n你说：").strip(), "", ""), ("", "", ""))  # type: ignore[assignment]
            for text, reply, note in items:
                print(f"\n== 指令：{text}" + (f"   （{note}）" if note else "") + " ==", flush=True)
                t0 = s.clock.now_s()
                res = g.handle(text)
                flush()
                while res.clarification is not None:
                    q = res.clarification
                    print(f"   🤖 {q.question}", flush=True)
                    for i, o in enumerate(q.options, 1):
                        print(f"      {i}. {o['label']}", flush=True)
                    if reply:
                        opt = next((o for o in q.options if reply in o["label"]), q.options[0])
                        print(f"   🧑 {opt['label']}", flush=True)
                    elif a.interactive or a.instructions:
                        k = input("   选哪个（序号）：").strip()
                        opt = (
                            q.options[int(k) - 1]
                            if k.isdigit() and 0 < int(k) <= len(q.options)
                            else q.options[0]
                        )
                    else:
                        opt = q.options[0]
                    res = g.answer(opt["value"])
                    flush()
                print(
                    f"   → {'✓ 完成' if res.success else '✗ ' + res.reason}   仿真用时 {s.clock.now_s() - t0:.0f} s",
                    flush=True,
                )
            if viewer is not None and not a.interactive:
                print("\n演示结束。关闭窗口退出。", flush=True)
                while viewer.is_running():
                    time.sleep(0.2)
        except _Closed:
            print("\n窗口已关闭，退出", flush=True)
        except (KeyboardInterrupt, EOFError) as exc:
            print(f"\n已退出（{type(exc).__name__}）", flush=True)
        finally:
            if viewer is not None:
                viewer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
