#!/usr/bin/env python3
"""从源头工程同步全屋资产（契约 I8 / I9，系统收敛 P5）。仿真仓库不再放源头拷贝（旧的 body/、living_room/source/ 已移到 _backup）。

    python3 tools/sync_home_assets.py            # 同步 + 校验 + 门洞检查 + 生成全屋 MJCF
    python3 tools/sync_home_assets.py --check    # 只校验入库的产物（不需要 ai_3d / ai_robots_body 在旁边）

来源（工作区里的兄弟工程；不在就只校验现有产物）：
  ai_3d/output/scene.json                 ← ai_3d: ./run.sh scene（Blender 导出，带 room / rooms / doorways）
  ai_robots_body/deliverables/spec.json   ← ai_robots_body: blender -b --python blender/build_robot.py（带 model、footprint_m）
产物（入库，仓库单独 clone 也能跑仿真和测试）：
  assets/scenes/home/scene.json、assets/scenes/home/home_humanoid.xml（configs/scenes/home_humanoid.yaml 生成）
  assets/robots/wdh1s/spec.json
  assets/scenes/home/doorways.json        门洞检查结果：哪些门机器人底盘过得去（余量 ≥ 3 cm/侧）
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT.parent
CONTRACT = ROOT / "contracts" / "system"
SRC_SCENE = WS / "ai_3d" / "output" / "scene.json"
SRC_SPEC = WS / "ai_robots_body" / "deliverables" / "spec.json"
DST_SCENE = ROOT / "assets" / "scenes" / "home" / "scene.json"
DST_SPEC = ROOT / "assets" / "robots" / "wdh1s" / "spec.json"
DOORWAYS = ROOT / "assets" / "scenes" / "home" / "doorways.json"
MJCF_CFG = ROOT / "configs" / "scenes" / "home_humanoid.yaml"
MARGIN_PER_SIDE_M = 0.03


_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "null": type(None),
}


def _check(v, s: dict, path: str) -> list[str]:
    """JSON Schema 的一个子集（type/const/enum/required/properties/items/min/max/pattern），够 I8/I9 用；不引入新依赖。"""
    errs: list[str] = []
    t = s.get("type")
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(
            isinstance(v, _TYPES[x]) and not (x in ("integer", "number") and isinstance(v, bool))
            for x in ts
        ):
            return [f"{path}: 应为 {t}"]
    if "const" in s and v != s["const"]:
        errs.append(f"{path}: 应为 {s['const']!r}")
    if "enum" in s and v not in s["enum"]:
        errs.append(f"{path}: 不在 {s['enum']}")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in s and v < s["minimum"]:
            errs.append(f"{path}: 小于 {s['minimum']}")
        if "maximum" in s and v > s["maximum"]:
            errs.append(f"{path}: 大于 {s['maximum']}")
    if isinstance(v, str):
        if "pattern" in s and not re.search(s["pattern"], v):
            errs.append(f"{path}: 不匹配 {s['pattern']}")
        if len(v) < s.get("minLength", 0) or len(v) > s.get("maxLength", 10**9):
            errs.append(f"{path}: 长度不对")
    if isinstance(v, dict):
        errs += [f"{path}.{k}: 缺字段" for k in s.get("required", []) if k not in v]
        for k, sub in s.get("properties", {}).items():
            if k in v:
                errs += _check(v[k], sub, f"{path}.{k}")
    if isinstance(v, list):
        if len(v) < s.get("minItems", 0) or len(v) > s.get("maxItems", 10**9):
            errs.append(f"{path}: 条数 {len(v)} 不对")
        if "items" in s:
            for i, x in enumerate(v):
                errs += _check(x, s["items"], f"{path}[{i}]")
                if len(errs) > 20:
                    break
    return errs


def validate(path: Path, schema: Path) -> None:
    errs = _check(
        json.loads(path.read_text(encoding="utf-8")),
        json.loads(schema.read_text(encoding="utf-8")),
        path.name,
    )
    if errs:
        raise SystemExit(f"{path.relative_to(ROOT)} 不合契约：" + "；".join(errs[:5]))


def doorway_check(scene: dict, spec: dict) -> dict:
    w = float(spec["footprint_m"]["width_x"])
    need = round(w + 2 * MARGIN_PER_SIDE_M, 3)
    rows = []
    for d in scene["doorways"]:
        ok = d["width_m"] >= need
        rows.append(
            {
                "name": d["name"],
                "room": d.get("room"),
                "width_m": d["width_m"],
                "clearance_per_side_m": round((d["width_m"] - w) / 2, 3),
                "passable": ok,
            }
        )
    blocked = sorted({r["name"] for r in rows if not r["passable"]})
    return {
        "robot": spec["model"],
        "footprint_width_m": w,
        "required_width_m": need,
        "doorways": rows,
        "blocked": blocked,
    }


def main(argv: list[str]) -> int:
    check_only = "--check" in argv
    if not check_only:
        for src, dst in ((SRC_SCENE, DST_SCENE), (SRC_SPEC, DST_SPEC)):
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                print(f"同步 {src.relative_to(WS)} → {dst.relative_to(ROOT)}")
            else:
                print(f"跳过 {src.relative_to(WS)}（不在；只校验现有产物）")
    validate(DST_SCENE, CONTRACT / "i8" / "scene.schema.json")
    validate(DST_SPEC, CONTRACT / "i9" / "body-spec.schema.json")
    scene = json.loads(DST_SCENE.read_text(encoding="utf-8"))
    spec = json.loads(DST_SPEC.read_text(encoding="utf-8"))
    report = doorway_check(scene, spec)
    if check_only:
        on_disk = json.loads(DOORWAYS.read_text(encoding="utf-8"))
        if on_disk != report:
            print("doorways.json 过期：重跑 tools/sync_home_assets.py")
            return 1
    else:
        DOORWAYS.write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        r = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "build_mjcf_scene.py"), str(MJCF_CFG)], cwd=ROOT
        )
        if r.returncode != 0:
            return r.returncode
    print(
        f"I8/I9 合契约；{len(scene['rooms'])} 个房间；门洞 {len(report['doorways'])} 个，底盘过不去 {len(report['blocked'])} 个：{report['blocked']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
