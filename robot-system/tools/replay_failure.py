#!/usr/bin/env python3
"""失败回放（路线图 A4）：读取飞行记录，离线重跑"感知 → 世界模型 → 落地 → 编译"，对比当时的决策。

    python tools/replay_failure.py list    [--root $EMB_DATA_DIR/flight_records]    # 列出记录 + 按错误码统计
    python tools/replay_failure.py show    <记录目录>                                # 当时的指令、计划、步骤、日志
    python tools/replay_failure.py replay  <记录目录> [--nav configs/nav/living_room.yaml]

`replay` 不需要机器人和仿真：用记录里的相机帧 + 相机位姿重新做开放词汇检测，重建世界模型，
再用当前代码重新解析指令、落地、编译。输出"当时 vs 现在"的计划差异——改了代码后立刻知道这个失败是否还会出现。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np

from emb_apps.flight_recorder import list_records, load, summarize, to_camera_frame
from emb_core.config import load_yaml


def _default_root() -> Path:
    return Path(os.environ.get("EMB_DATA_DIR", ROOT / "outputs")) / "flight_records"


def cmd_list(a: argparse.Namespace) -> int:
    paths = list_records(a.root)
    recs = [load(p) for p in paths]
    for r in recs:
        ex = r.meta.get("explanation") or {}
        print(
            f"{r.path.name}  {ex.get('code', '?'):>9}  {r.meta.get('instruction', '')}  → {r.reason}"
        )
    print(f"\n共 {len(recs)} 条。按错误码：")
    for code, n in summarize(recs):
        print(f"  {code:>9}  {n}")
    return 0


def cmd_show(a: argparse.Namespace) -> int:
    r = load(a.path)
    m = r.meta
    print(f"指令：{m.get('instruction')}\n意图：{m.get('intent')}\n原因：{r.reason}")
    ex = m.get("explanation") or {}
    print(f"解释：{ex.get('code')} {ex.get('title')} —— {ex.get('advice')}")
    print(
        "计划："
        + " → ".join(
            f"{s['skill']}({', '.join(map(str, s['args'].values()))})" for s in m.get("plan", [])
        )
    )
    print("步骤：")
    for s in m.get("steps", []):
        print("  ", s)
    print(f"世界模型（{len(m.get('world', []))} 个实例）：")
    for o in m.get("world", []):
        print(f"   {o['id']:>7}  {o.get('description')}")
    print(f"帧：{len(r.frames)}；日志尾部：")
    for line in m.get("log", [])[-12:]:
        print("   |", line)
    return 0


def cmd_replay(a: argparse.Namespace) -> int:
    from emb_core.geometry import Transform
    from emb_mapping.color_calibration import ColorCorrection
    from emb_mapping.open_vocab import OpenVocabDetector
    from emb_mapping.projection import detection_to_map, mask_to_map
    from emb_mapping.rgbd_detector import DetectorConfig, ObjectCatalog, RgbdObjectDetector
    from emb_mapping.scene_graph import SceneGraph, Surface
    from emb_task.generalist import GeneralistCompiler, Vocabulary
    from emb_task.intent import RuleIntentParser

    r = load(a.path)
    m = r.meta
    nav = load_yaml(Path(a.nav))
    configs = ROOT / "configs"
    per = dict(nav.get("perception", {}))
    world_cfg = dict(nav.get("world") or {})
    vocab = Vocabulary.from_dict(
        load_yaml(configs / "task" / f"{world_cfg.get('vocabulary', 'generalist')}.yaml")
    )
    surfaces = [
        Surface(
            k,
            tuple(v["bounds_xy_m"]),
            float(v["z_m"]),
            place=str(v.get("place", "")),  # type: ignore[arg-type]
            names=tuple(v.get("names", ())),
        )
        for k, v in (m.get("surfaces") or {}).items()
    ]
    world = SceneGraph(surfaces) if surfaces else SceneGraph.from_config(world_cfg)
    cat_path = configs / "perception" / f"{per.get('catalog', 'living_room_objects')}.yaml"
    catalog = (
        ObjectCatalog.from_dict(load_yaml(cat_path)) if cat_path.is_file() else ObjectCatalog()
    )

    current = {"T": np.eye(4)}
    seg = RgbdObjectDetector(
        catalog,
        lambda: Transform.from_matrix(current["T"]),
        DetectorConfig(**dict(per.get("detector", {}))),
    )
    det = OpenVocabDetector(
        seg,
        catalog,
        None,
        tuple(sorted(set(vocab.categories.values()))),
        color_correction=ColorCorrection.from_dict(per.get("color_correction")),
    )
    for f in r.frames:
        current["T"] = f.T_world_cam
        frame = to_camera_frame(f)
        T = Transform.from_matrix(f.T_world_cam)
        for d in det.detect(frame):
            p = mask_to_map(d, frame, T)
            if p is None:
                p = detection_to_map(d, frame, T)
            if p is not None:
                world.observe(d.label, p, f.stamp_s, d.score, getattr(d, "attributes", None))
    snap = []
    for o in world.objects.values():
        at = o.attributes
        snap.append(
            {
                "id": o.id,
                "category": o.category,
                "color": at.color if at else None,
                "size": at.size if at else None,
                "surface": o.surface,
                "held_by": None,
                "position": [float(v) for v in o.position_m],
                "confidence": 1.0,
                "description": o.describe_zh(vocab.category_zh),
            }
        )
    print(
        f"重放感知：{len(r.frames)} 帧 → {len(snap)} 个实例（当时世界模型 {len(m.get('world', []))} 个）"
    )
    for o in snap:
        print(f"   {o['id']:>7}  {o['description']}（{o['surface']}）")
    # 当时的世界模型作为落地依据（重放感知只看到失败前最后几帧，不代表全屋）
    objs = m.get("world") or snap
    compiler = GeneralistCompiler(
        vocab, {s.id: s.place for s in world.surfaces.values() if s.place}
    )
    try:
        intent = RuleIntentParser().parse(str(m.get("instruction", "")))
        pose = m.get("robot_pose")
        comp = compiler.compile(intent, objs, tuple(pose) if pose else None)  # type: ignore[arg-type]
    except Exception as exc:
        print(f"现在：无法编译（{type(exc).__name__}: {exc}）")
        return 1
    now = [{"skill": s.skill, "args": dict(s.args)} for s in comp.plan.steps] if comp.plan else []
    then = m.get("plan", [])
    print("当时计划：" + json.dumps(then, ensure_ascii=False))
    if comp.clarification is not None:
        print(f"现在：会先追问 —— {comp.clarification.question}")
    else:
        print("现在计划：" + json.dumps(now, ensure_ascii=False))
        print("计划相同" if now == then else "计划不同（代码或规则改动影响了这个用例）")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--root", type=Path, default=_default_root())
    p.set_defaults(func=cmd_list)
    p = sub.add_parser("show")
    p.add_argument("path", type=Path)
    p.set_defaults(func=cmd_show)
    p = sub.add_parser("replay")
    p.add_argument("path", type=Path)
    p.add_argument("--nav", default=str(ROOT / "configs" / "nav" / "living_room.yaml"))
    p.set_defaults(func=cmd_replay)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    raise SystemExit(main())
