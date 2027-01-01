#!/usr/bin/env python3
"""场景描述 JSON（Blender 导出）+ 场景配置 → MuJoCo MJCF（ADR-0019）。

    python3 tools/build_mjcf_scene.py configs/scenes/living_room_dining.yaml

只依赖标准库 + numpy + PyYAML（不需要 Blender 和 MuJoCo）。输出的 MJCF：
- 静态物体按体素类型重建为 geom（box / cylinder / sphere），工作区内参与碰撞，工作区外只可见；
- 机器人模型整体放到 `robot_base` 位姿下（把机器人 MJCF 的 worldbody 包进一个带位姿的 body）；
- 可抓取物体为 freejoint body；碗等容器用开口盒近似；
- 相机：新增的头部相机 + 可选的 Blender 相机；灯光：取最强的若干个；
- keyframe：机械臂初始关节角 + 各物体初始位姿（qpos 顺序与 body 定义顺序一致）。

生成结果是普通文本文件，提交到仓库；改了 Blender 场景或配置后重新生成。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCHEMA_VERSION = 1


# ---------------------------------------------------------------- 几何工具


def quat_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def yaw_quat(yaw_deg: float) -> list[float]:
    h = math.radians(yaw_deg) / 2
    return [math.cos(h), 0.0, 0.0, math.sin(h)]


def lookat_quat(pos: Sequence[float], target: Sequence[float]) -> list[float]:
    """MuJoCo 相机看向局部 -Z、上方为 +Y：由位置和注视点求四元数 (w, x, y, z)。"""
    p, t = np.asarray(pos, float), np.asarray(target, float)
    f = t - p
    f /= np.linalg.norm(f)
    z = -f
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    return mat_to_quat(R)


def mat_to_quat(R: np.ndarray) -> list[float]:
    tr = float(np.trace(R))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = (
            0.25 * s,
            (R[2, 1] - R[1, 2]) / s,
            (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s,
        )
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (
            (R[2, 1] - R[1, 2]) / s,
            0.25 * s,
            (R[0, 1] + R[1, 0]) / s,
            (R[0, 2] + R[2, 0]) / s,
        )
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (
            (R[0, 2] - R[2, 0]) / s,
            (R[0, 1] + R[1, 0]) / s,
            0.25 * s,
            (R[1, 2] + R[2, 1]) / s,
        )
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (
            (R[1, 0] - R[0, 1]) / s,
            (R[0, 2] + R[2, 0]) / s,
            (R[1, 2] + R[2, 1]) / s,
            0.25 * s,
        )
    q = np.array([w, x, y, z])
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return [float(v) for v in q]


def fmt(v: Sequence[float], nd: int = 5) -> str:
    return " ".join(f"{float(x):.{nd}g}" if abs(float(x)) >= 1e-9 else "0" for x in v)


# ---------------------------------------------------------------- 过滤


def _dist_xy(p: Sequence[float], c: Sequence[float]) -> float:
    return math.hypot(p[0] - c[0], p[1] - c[1])


_ROOM_CODE = re.compile(r"^[A-Z]{1,3}_")


def _has_prefix(name: str, prefixes: Any) -> bool:
    """前缀匹配；全屋场景的物体名带房间代号（`MB_Curtain_Pink`、`KD_Skirt_E`），去掉代号再比一次。
    只去掉 1–3 个大写字母加下划线的代号：客餐厅里 `Cab_`、`Sofa_` 这类名字不受影响。"""
    ps = tuple(prefixes or ())
    return name.startswith(ps) or _ROOM_CODE.sub("", name).startswith(ps) if ps else False


def classify(obj: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    """返回 'collide' / 'visual' / 'drop'。"""
    name = str(obj["name"])
    if name in set(cfg.get("remove_objects", [])):
        return "drop"
    if obj.get("collection") in set(cfg.get("drop_collections", [])):
        return "drop"
    visual_collection = obj.get("collection") in set(cfg.get("visual_only_collections", []))
    if _has_prefix(name, cfg.get("drop_prefixes")):
        return "drop"
    ws = cfg["workspace"]
    if (
        min(obj["half_extents"]) < float(ws["min_half_extent_m"])
        and max(obj["half_extents"]) < 0.05
    ):
        return "drop"
    # 大物体（墙、地面）按包围盒到工作区中心的最近距离判断，避免中心远、实际贴近工作区时被丢弃
    c = ws["center_xy_m"]
    cx, cy = obj["center"][0], obj["center"][1]
    hx, hy = obj["half_extents"][0], obj["half_extents"][1]
    dx = max(0.0, abs(cx - c[0]) - hx)
    dy = max(0.0, abs(cy - c[1]) - hy)
    d = math.hypot(dx, dy)
    if d > float(ws["visual_radius_m"]):
        return "drop"
    if visual_collection or _has_prefix(name, cfg.get("visual_only_prefixes")):
        return "visual"
    if d > float(ws["collide_radius_m"]):
        return "visual"
    return "collide"


# ---------------------------------------------------------------- MJCF 生成


def _geom(parent: ET.Element, obj: Mapping[str, Any], role: str, idx: int) -> ET.Element:
    shape = obj.get("shape", "box")
    half = obj["half_extents"]
    attrs: dict[str, str] = {
        "name": f"s{idx}_{obj['name']}"[:120],
        "pos": fmt(obj["center"]),
        "quat": fmt(obj["quat_wxyz"]),
        "rgba": fmt(obj["rgba"], 3),
    }
    if shape == "sphere" and max(half) - min(half) < 0.25 * max(half):
        attrs.update(type="sphere", size=fmt([max(half)]))
    elif shape == "sphere":
        attrs.update(type="ellipsoid", size=fmt(half))
    elif shape == "cylinder":
        attrs.update(type="cylinder", size=fmt([max(half[0], half[1]), half[2]]))
    else:
        attrs.update(type="box", size=fmt(half))
    if role == "visual":
        attrs.update(contype="0", conaffinity="0", group="1")
    else:
        attrs.update(group="0", friction="0.9 0.005 0.0001")
    return ET.SubElement(parent, "geom", attrs)


def _object_body(parent: ET.Element, name: str, spec: Mapping[str, Any]) -> ET.Element:
    body = ET.SubElement(parent, "body", {"name": name, "pos": fmt(spec["pos_m"])})
    ET.SubElement(body, "freejoint", {"name": f"{name}_free"})
    rgba = fmt(spec.get("rgba", [0.8, 0.8, 0.8, 1]), 3)
    friction = fmt(spec.get("friction", [1.0, 0.005, 0.0001]))
    mass = float(spec.get("mass_kg", 0.05))
    hx, hy, hz = (float(v) for v in spec["half_extents_m"])
    geom = spec.get("geom", "box")
    if geom == "tray":
        w = float(spec.get("wall_m", 0.004))
        parts = [
            ((0, 0, -hz + w / 2), (hx, hy, w / 2)),
            ((hx - w / 2, 0, 0), (w / 2, hy, hz)),
            ((-hx + w / 2, 0, 0), (w / 2, hy, hz)),
            ((0, hy - w / 2, 0), (hx, w / 2, hz)),
            ((0, -hy + w / 2, 0), (hx, w / 2, hz)),
        ]
        for i, (p, s) in enumerate(parts):
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"{name}_g{i}",
                    "type": "box",
                    "pos": fmt(p),
                    "size": fmt(s),
                    "mass": f"{mass / len(parts):.5g}",
                    "rgba": rgba,
                    "friction": friction,
                    "condim": "4",
                },
            )
    elif geom == "cylinder" and spec.get("collision") == "box":
        # 圆柱外观 + 盒子碰撞：盒子与指垫的接触稳定（圆柱与盒子指垫的接触在夹紧时会被穿透）
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_geom",
                "type": "box",
                "size": fmt([hx * 0.95, hx * 0.95, hz]),
                "mass": f"{mass:.5g}",
                "rgba": "0 0 0 0",
                "friction": friction,
                "condim": "4",
                "group": "3",
            },
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_visual",
                "type": "cylinder",
                "size": fmt([hx, hz]),
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
                "mass": "0",
                "group": "1",
            },
        )
    else:
        size = (
            fmt([hx, hy, hz])
            if geom == "box"
            else fmt([hx, hz])
            if geom == "cylinder"
            else fmt([hx])
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_geom",
                "type": geom,
                "size": size,
                "mass": f"{mass:.5g}",
                "rgba": rgba,
                "friction": friction,
                "condim": "4",
            },
        )
    return body


def _robot_parts(robot_path: Path) -> tuple[ET.Element, list[ET.Element]]:
    """读取机器人 MJCF：返回其 worldbody 与需要合并到顶层的其他节（default / actuator / ...）。"""
    root = ET.parse(robot_path).getroot()
    wb = root.find("worldbody")
    if wb is None:
        raise SystemExit(f"机器人模型没有 worldbody：{robot_path}")
    others = [el for el in root if el.tag not in ("worldbody", "compiler", "option")]
    return wb, others


def build(cfg: Mapping[str, Any], cfg_dir: Path) -> tuple[ET.ElementTree, dict[str, Any]]:
    scene = json.loads((cfg_dir / cfg["source"]).read_text(encoding="utf-8"))
    if scene.get("schema_version") != SCHEMA_VERSION:
        raise SystemExit(f"场景 JSON schema_version 应为 {SCHEMA_VERSION}")
    robot_wb, robot_other = _robot_parts(cfg_dir / cfg["robot"])

    mj = ET.Element("mujoco", {"model": cfg.get("model_name", "scene")})
    ET.SubElement(mj, "compiler", {"angle": "radian", "autolimits": "true"})
    # 物理选项：默认值 + 场景配置 `physics` 覆盖（抓取搬运场景用 cone=elliptic、impratio=10 抑制接触蠕滑）
    option = {"timestep": "0.002", "integrator": "implicitfast"}
    option.update({str(k): str(v) for k, v in dict(cfg.get("physics") or {}).items()})
    ET.SubElement(mj, "option", option)
    ET.SubElement(mj, "size", {"memory": "64M"})
    vis = ET.SubElement(mj, "visual")
    ET.SubElement(vis, "global", {"offwidth": "640", "offheight": "480"})
    ET.SubElement(vis, "headlight", {"ambient": "0.35 0.35 0.35", "diffuse": "0.4 0.4 0.4"})
    ET.SubElement(vis, "quality", {"shadowsize": "2048"})
    for el in robot_other:
        mj.append(el)
    wb = ET.SubElement(mj, "worldbody")

    stats = {"collide": 0, "visual": 0, "drop": 0}
    if cfg.get("ground_plane", False):
        # Blender 地面是 0.2 mm 厚的盒子，掉落的物体可能穿透；加一个不可见的无限地面兜底
        ET.SubElement(
            wb,
            "geom",
            {
                "name": "ground",
                "type": "plane",
                "size": "0 0 1",
                "pos": "0 0 0",
                "rgba": "0 0 0 0",
                "group": "3",
                "friction": "0.9 0.005 0.0001",
            },
        )
    for i, obj in enumerate(scene["objects"]):
        role = classify(obj, cfg)
        stats[role] += 1
        if role != "drop":
            _geom(wb, obj, role, i)

    # 机器人：包进带位姿的 body
    rb = cfg["robot_base"]
    mount = ET.SubElement(
        wb,
        "body",
        {
            "name": "robot_mount",
            "pos": fmt(rb["pos_m"]),
            "quat": fmt(yaw_quat(float(rb.get("yaw_deg", 0)))),
        },
    )
    for el in robot_wb:
        mount.append(el)

    # 可抓取物体
    objects = cfg.get("objects", {})
    for name, spec in objects.items():
        _object_body(wb, name, spec)

    # 行人（mocap body：由仿真按轨迹驱动，不受物理影响、能挡住机器人与激光；ADR-0021 动态障碍）
    for name, spec in dict(cfg.get("pedestrians") or {}).items():
        body = ET.SubElement(
            wb, "body", {"name": name, "mocap": "true", "pos": fmt(spec["park_m"])}
        )
        r, h = float(spec.get("radius_m", 0.2)), float(spec.get("height_m", 1.7))
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_body",
                "type": "capsule",
                "size": fmt([r, (h - 2 * r) / 2]),
                "pos": fmt([0, 0, h / 2]),
                "rgba": "0.85 0.65 0.45 1",
                "group": "0",
            },
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{name}_head",
                "type": "sphere",
                "size": "0.11",
                "pos": fmt([0, 0, h + 0.05]),
                "rgba": "0.9 0.75 0.6 1",
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
            },
        )

    # 充电桩（静态，可见 + 可碰撞，机器人停靠在它前方）
    dock = cfg.get("charging_dock")
    if dock:
        ET.SubElement(
            wb,
            "geom",
            {
                "name": "charging_dock",
                "type": "box",
                "pos": fmt(dock["pos_m"]),
                "size": fmt(dock.get("half_extents_m", [0.08, 0.2, 0.12])),
                "rgba": "0.2 0.8 0.3 1",
                "group": "0",
                "friction": "0.9 0.005 0.0001",
            },
        )

    # 相机
    blender_cams = {c["name"]: c for c in scene.get("cameras", [])}
    for name, spec in cfg.get("cameras", {}).items():
        if "from_blender" in spec:
            c = blender_cams.get(spec["from_blender"])
            if c is None or c.get("type") != "PERSP":
                continue
            ET.SubElement(
                wb,
                "camera",
                {
                    "name": name,
                    "pos": fmt(c["pos"]),
                    "quat": fmt(c["quat_wxyz"]),
                    "fovy": f"{c['fovy_deg']:.4g}",
                },
            )
        else:
            ET.SubElement(
                wb,
                "camera",
                {
                    "name": name,
                    "pos": fmt(spec["pos_m"]),
                    "quat": fmt(lookat_quat(spec["pos_m"], spec["lookat_m"])),
                    "fovy": f"{float(spec.get('fovy_deg', 60)):.4g}",
                },
            )

    # 灯光：按功率取前 N 个，方向光统一为 spot 近似
    lights = sorted(scene.get("lights", []), key=lambda lt: -float(lt.get("energy_w", 0)))[
        : int(cfg.get("max_lights", 6))
    ]
    emax = max((float(lt["energy_w"]) for lt in lights), default=1.0) or 1.0
    for i, light in enumerate(lights):
        k = 0.25 + 0.55 * float(light["energy_w"]) / emax
        ET.SubElement(
            wb,
            "light",
            {
                "name": f"l{i}_{light['name']}"[:60],
                "pos": fmt(light["pos"]),
                "dir": fmt(light["dir"]),
                "diffuse": fmt([k * c for c in light.get("color", [1, 1, 1])], 3),
                "directional": "false",
                "castshadow": "false" if i else "true",
                "attenuation": "1 0 0",
                "cutoff": "80",
            },
        )

    # keyframe：机械臂关节 + 各物体 7 维 freejoint
    kf = cfg.get("keyframe")
    if kf:
        qpos = [float(v) for v in kf["arm_qpos"]]
        # 机器人模型里不受执行器直接控制的附加关节（如夹爪手指滑块），按 MJCF 定义顺序追加
        qpos += [float(v) for v in kf.get("extra_qpos", [])]
        for spec in objects.values():
            qpos += [float(v) for v in spec["pos_m"]] + [1.0, 0.0, 0.0, 0.0]
        key = ET.SubElement(mj, "keyframe")
        # ctrl 默认与 arm_qpos 相同（全是位置执行器时）；有速度执行器等情况时单独给出
        ctrl = kf.get("ctrl", kf["arm_qpos"])
        ET.SubElement(
            key, "key", {"name": kf.get("name", "home"), "qpos": fmt(qpos, 6), "ctrl": fmt(ctrl, 6)}
        )
        stats["qpos_len"] = len(qpos)
    stats["objects"] = list(objects)
    stats["cameras"] = [c.get("name") for c in wb.findall("camera")]
    stats["lights"] = len(lights)
    ET.indent(mj, space=" ")
    return ET.ElementTree(mj), stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("--out", default=None, help="覆盖配置中的 output")
    a = ap.parse_args(argv)
    cfg_path = Path(a.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    tree, stats = build(cfg, cfg_path.parent)
    out = Path(a.out) if a.out else (cfg_path.parent / cfg["output"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"<!-- 由 tools/build_mjcf_scene.py 从 {cfg['source']} 生成，不要手工修改。\n"
        f"     碰撞几何 {stats['collide']} 个，仅可见 {stats['visual']} 个，丢弃 {stats['drop']} 个。 -->\n"
    )
    out.write_text(
        header + ET.tostring(tree.getroot(), encoding="unicode") + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(out), **stats}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
