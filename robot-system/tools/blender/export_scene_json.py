"""Blender → 场景描述 JSON（ADR-0019）。全屋场景的正式来源是 ai_3d 的 tools/export_scene.py（契约 I8，带 room 字段），
由 tools/sync_home_assets.py 同步到 assets/scenes/home/；本脚本保留给单独的客餐厅场景。在 Blender 中运行：

    blender -b ../ai_3d/output/living_room.blend \\
        --python tools/blender/export_scene_json.py -- --out assets/scenes/living_room/scene.json

逐个网格物体导出：名称、所属 Collection、世界坐标系下的定向包围盒（中心、半尺寸、旋转）、
基本形状猜测（box / cylinder / sphere）、颜色（材质的 viewport `diffuse_color`，sRGB 显示色）。
相机导出位置、朝向和竖直视场角；灯光导出位置、方向、类型和强度。

不导出网格三角面：本场景由脚本用盒体 / 圆柱 / 球生成（build_living_room.py），
用原始体素重建碰撞体比网格更快、接触更稳定。倒角修改器不影响包围盒。
"""

from __future__ import annotations

import json
import math
import sys

import bpy
from mathutils import Vector

SCHEMA_VERSION = 1


def _args() -> dict:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    out = {"out": "scene.json"}
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            out["out"] = argv[i + 1]
    return out


def _collection(ob) -> str:
    cols = [c.name for c in ob.users_collection]
    return cols[0] if cols else ""


def _visible(ob) -> bool:
    return not (ob.hide_render or ob.hide_get())


def _shape(ob) -> str:
    """按网格名称来源和顶点分布猜测体素类型（本场景的 box/cyl/sphere 生成器命名不同）。"""
    me = ob.data
    n = len(me.vertices)
    if n == 8:
        return "box"
    if n == 0:
        return "none"
    # 圆柱：顶点分布在两个平面上；球：顶点到中心距离几乎相等
    co = [v.co for v in me.vertices]
    c = sum(co, Vector()) / n
    radii = [(v - c).length for v in co]
    rmin, rmax = min(radii), max(radii)
    if rmax > 1e-9 and (rmax - rmin) / rmax < 0.02:
        return "sphere"
    zs = sorted({round(v.z, 5) for v in co})
    if len(zs) == 2:
        return "cylinder"
    return "box"


def _color(ob) -> list[float]:
    for slot in ob.material_slots:
        m = slot.material
        if m is not None:
            r, g, b, a = m.diffuse_color
            return [round(r, 4), round(g, 4), round(b, 4), round(a, 4)]
    return [0.7, 0.7, 0.7, 1.0]


def _obb(ob) -> tuple[list[float], list[float], list[float]]:
    """世界坐标定向包围盒：中心、半尺寸、旋转四元数 (w, x, y, z)。缩放吸收进半尺寸。"""
    mw = ob.matrix_world
    loc, rot, scale = mw.decompose()
    corners = [Vector(c) for c in ob.bound_box]  # 局部坐标
    lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    center_local = (lo + hi) / 2
    half = [(hi[i] - lo[i]) / 2 * abs(scale[i]) for i in range(3)]
    center_world = mw @ center_local
    return (
        [round(v, 6) for v in center_world],
        [round(max(h, 1e-4), 6) for h in half],
        [round(v, 6) for v in (rot.w, rot.x, rot.y, rot.z)],
    )


def export() -> dict:
    scene = bpy.context.scene
    objects, cameras, lights = [], [], []
    for ob in scene.objects:
        if ob.type == "MESH" and _visible(ob):
            center, half, quat = _obb(ob)
            objects.append(
                {
                    "name": ob.name,
                    "collection": _collection(ob),
                    "shape": _shape(ob),
                    "center": center,
                    "half_extents": half,
                    "quat_wxyz": quat,
                    "rgba": _color(ob),
                    "parent": ob.parent.name if ob.parent else None,
                }
            )
        elif ob.type == "CAMERA":
            cam = ob.data
            loc, rot, _ = ob.matrix_world.decompose()
            # Blender 相机看向局部 -Z，上方为局部 +Y；与 MuJoCo 相机约定相同
            aspect_w = scene.render.resolution_x or 1280
            aspect_h = scene.render.resolution_y or 960
            fovy = 2 * math.atan((cam.sensor_width / 2) / cam.lens * (aspect_h / aspect_w)) if cam.type == "PERSP" else 0
            cameras.append(
                {
                    "name": ob.name,
                    "pos": [round(v, 6) for v in loc],
                    "quat_wxyz": [round(v, 6) for v in (rot.w, rot.x, rot.y, rot.z)],
                    "fovy_deg": round(math.degrees(fovy), 3),
                    "type": cam.type,
                }
            )
        elif ob.type == "LIGHT":
            ld = ob.data
            loc, rot, _ = ob.matrix_world.decompose()
            direction = rot @ Vector((0, 0, -1))
            lights.append(
                {
                    "name": ob.name,
                    "type": ld.type,
                    "pos": [round(v, 6) for v in loc],
                    "dir": [round(v, 6) for v in direction],
                    "energy_w": float(ld.energy),
                    "color": [round(c, 4) for c in ld.color],
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "source": bpy.data.filepath,
        "unit": "m",
        "up_axis": "Z",
        "objects": objects,
        "cameras": cameras,
        "lights": lights,
    }


def main() -> None:
    a = _args()
    data = export()
    with open(a["out"], "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"[export] objects={len(data['objects'])} cameras={len(data['cameras'])} lights={len(data['lights'])} → {a['out']}")


if __name__ == "__main__":
    main()
