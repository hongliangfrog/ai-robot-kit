#!/usr/bin/env python3
"""台面登记（路线图 A2）：机器人依次去每个命名地点看一眼 → 自动发现水平台面 → 写出 `world.surfaces` 草稿。

    # 仿真：与人工登记的台面对比（验收自动发现的精度）
    MUJOCO_GL=egl python tools/register_surfaces.py --experiment humanoid_general --compare

    # 真机：建图、标地点之后运行；输出草稿，人确认名字后合并进 configs/nav/home_real.yaml 的 world 段
    python tools/register_surfaces.py --experiment humanoid_real --out outputs/surfaces_draft.yaml

每张台面的操作点默认取离台面中心最近的命名地点；名字留空（`names: []`），由操作员填写（"餐桌""柜台"）。
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import yaml

from emb_core.config import load_experiment, load_yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiment", required=True)
    ap.add_argument(
        "--places", default="", help="去哪些地点看（逗号分隔，默认全部，home / charger 除外）"
    )
    ap.add_argument("--out", default=str(ROOT / "outputs" / "surfaces_draft.yaml"))
    ap.add_argument(
        "--compare", action="store_true", help="与导航配置中已登记的 world.surfaces 对比"
    )
    a = ap.parse_args(argv)

    from emb_apps.build import build_session
    from emb_apps.humanoid import build_agent, reset_agent, start_on_robot
    from emb_mapping.surface_discovery import (
        DiscoveryConfig,
        compare,
        discover,
        merge,
        nearest_place,
    )

    configs = ROOT / "configs"
    cfg = load_experiment(a.experiment, config_root=configs)
    nav = load_yaml(configs / "nav" / f"{cfg['nav']}.yaml")
    s = build_session(cfg, configs, with_policy=False)
    s.robot.connect()
    try:
        agent = build_agent(s, nav, configs)
        if s.is_sim:
            reset_agent(agent, agent.places["home"])
        elif not start_on_robot(agent):
            print("重定位失败：把机器人推到已知地点后重试", file=sys.stderr)
            return 2
        want = [p.strip() for p in a.places.split(",") if p.strip()] or [
            k for k in agent.places if k not in ("home", "charger")
        ]
        dc = DiscoveryConfig()
        found = []
        for place in want:
            r = agent.navigate(place)
            if not r.ok:
                print(f"  {place}：去不了（{r.reason}），跳过")
                continue
            n0 = len(found)
            for _ in range(3):
                obs = s.robot.read_observation()
                found += discover(obs.images["head"], agent.T_world_cam(), dc, source=place)
                s.clock.sleep_until_s(s.clock.now_s() + 0.2)
            print(f"  {place}：{len(found) - n0} 个水平面候选")
        surfaces = merge(found, dc)
        places_xy = {
            k: (p.x_m, p.y_m) for k, p in agent.places.items() if k not in ("home", "charger")
        }
        draft = {}
        for i, c in enumerate(sorted(surfaces, key=lambda c: -c.area_m2)):
            place = next((src for src in c.sources), "") or nearest_place(c, places_xy)
            # 操作点应在台面附近（1.2 m 内），否则留空让操作员填
            px, py = places_xy.get(place, (math.inf, math.inf))
            if math.hypot(px - c.center_xy[0], py - c.center_xy[1]) > 1.2:
                place = ""
            draft[f"surface_{i + 1}"] = c.to_config(place=place)
            print(
                f"  surface_{i + 1}: 高 {c.z_m:.3f} m，范围 {[round(v, 2) for v in c.bounds_xy_m]}，"
                f"面积 {c.area_m2:.2f} m²，操作点 {place or '（待填）'}，来自 {c.sources}"
            )
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "# 自动发现的台面草稿（tools/register_surfaces.py）：确认后填写 names（中文叫法）与 room，\n"
            "# 把 id 改成有意义的名字（table / counter …），合并进导航配置的 world.surfaces。\n"
            + yaml.safe_dump({"surfaces": draft}, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        print(f"草稿已写入 {out}")
        if a.compare:
            reg = {
                k: (tuple(v["bounds_xy_m"]), float(v["z_m"]))
                for k, v in dict((nav.get("world") or {}).get("surfaces") or {}).items()
            }
            print("\n与已登记台面对比：")
            for row in compare(surfaces, reg):  # type: ignore[arg-type]
                print("  ", row)
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
