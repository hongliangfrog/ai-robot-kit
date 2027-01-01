#!/usr/bin/env python3
"""硬件描述生成器（迭代 v42 ~ v47）：`configs/hardware/<名>.yaml` → URDF / BOM / 质量报告 / Blender 参数。

    python tools/hw_gen.py urdf                 # → assets/robots/wheeled_humanoid/wheeled_humanoid.urdf
    python tools/hw_gen.py bom                  # → docs/hardware/wheeled_humanoid_spec.md
    python tools/hw_gen.py mass                 # 打印质量 / 质心 / 防倾覆加速度（JSON）
    python tools/hw_gen.py reach                # 各台面高度下左右臂的可达距离（迭代 v51）
    python tools/hw_gen.py blender              # → assets/robots/wheeled_humanoid/blender_params.json
    python tools/hw_gen.py all [--check]        # 全部；--check：提交的生成物与描述一致（CI 用）

Blender 模型（需要本机安装 Blender，手动执行，秒级）：

    blender --background --python tools/blender/build_robot.py -- \
        assets/robots/wheeled_humanoid/blender_params.json assets/robots/wheeled_humanoid/wheeled_humanoid.blend
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "emb_core" / "src"))

from emb_core.hardware import HardwareSpec, default_spec_path
from emb_core.hw_gen import (
    mass_report,
    static_tip_accel_limit,
    to_blender_json,
    to_bom_markdown,
    to_urdf,
)

TARGETS = ("urdf", "bom", "blender")


def outputs(spec: HardwareSpec) -> dict[str, tuple[Path, str]]:
    d = ROOT / "assets" / "robots" / spec.name
    return {
        "urdf": (d / f"{spec.name}.urdf", to_urdf(spec)),
        "bom": (ROOT / "docs" / "hardware" / f"{spec.name}_spec.md", to_bom_markdown(spec)),
        "blender": (
            d / "blender_params.json",
            json.dumps(to_blender_json(spec), ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=(*TARGETS, "mass", "reach", "statics", "all"))
    ap.add_argument("--spec", default=str(default_spec_path(ROOT / "configs")))
    ap.add_argument("--check", action="store_true", help="只检查已提交的生成物是否最新")
    a = ap.parse_args(argv)
    spec = HardwareSpec.load(a.spec)
    # 生成物头部写仓库内相对路径：绝对路径会随仓库位置变化，导致 --check 在换目录后误报过期
    src = Path(spec.source).resolve()
    if src.is_relative_to(ROOT):
        spec = dataclasses.replace(spec, source=src.relative_to(ROOT).as_posix())
    if a.what == "mass":
        rep = mass_report(spec)
        rep["static_tip_accel_limit_m_s2"] = round(static_tip_accel_limit(spec), 3)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return 0
    if a.what == "statics":  # 迭代 v52：最不利姿态的静力矩 / 额定力矩
        from emb_core.statics import worst_case

        print(json.dumps(worst_case(spec, spec.arm_sides[0]), ensure_ascii=False, indent=1))
        return 0
    if a.what == "reach":  # 迭代 v51：各台面高度的可达距离（约 1 ~ 2 秒）
        from emb_core.workspace import from_spec

        for side in spec.arm_sides:
            heights = [0.6, 0.65, 0.75, 0.92, 1.1]
            print(
                f"{side}：",
                json.dumps(from_spec(spec, side).reach_table(heights), ensure_ascii=False),
            )
        return 0
    outs = outputs(spec)
    names = TARGETS if a.what == "all" else (a.what,)
    stale = []
    for n in names:
        path, text = outs[n]
        if a.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(str(path.relative_to(ROOT)))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"已写入 {path.relative_to(ROOT)}")
    if stale:
        print(
            "以下生成物不是最新（运行 python tools/hw_gen.py all）：\n  " + "\n  ".join(stale),
            file=sys.stderr,
        )
        return 1
    if a.check:
        print("硬件生成物与描述一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
