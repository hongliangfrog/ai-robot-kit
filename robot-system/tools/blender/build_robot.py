"""Blender 机器人模型（迭代 v48）：`blender_params.json`（tools/hw_gen.py blender 生成）→ .blend / 渲染图 / glTF。

    blender --background --python tools/blender/build_robot.py -- \\
        assets/robots/wheeled_humanoid/blender_params.json outputs/wheeled_humanoid.blend \\
        [--render outputs/robot.png] [--glb outputs/robot.glb] [--samples 32]

只依赖 Blender 自带的 bpy / mathutils（不 import 本工程）；几何全部由 `emb_core.hw_gen.to_blender_json` 预先算好。
图元按部件分到 Collection：底盘、躯干、头部、左臂、右臂，便于在 Blender 里单独显示 / 替换为精细 CAD 网格。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy


def _args() -> dict:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("用法：blender -b --python build_robot.py -- params.json out.blend [--render png] [--glb glb]")
    out = {"params": argv[0], "blend": argv[1], "render": "", "glb": "", "samples": 32}
    for i, a in enumerate(argv):
        if a in ("--render", "--glb", "--samples") and i + 1 < len(argv):
            out[a[2:]] = argv[i + 1]
    return out


def _group(name: str) -> str:
    if name.startswith("left_"):
        return "左臂"
    if name.startswith("right_"):
        return "右臂"
    if name in ("head", "neck", "head_camera"):
        return "头部"
    if name == "torso":
        return "躯干"
    return "底盘"


def _clear() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _material(name: str, rgb: list) -> bpy.types.Material:
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.5 if name != "rubber" else 0.9
    m.diffuse_color = (*rgb, 1.0)
    return m


def _collection(name: str) -> bpy.types.Collection:
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def _primitive(p: dict, mats: dict) -> bpy.types.Object:
    kind = p["kind"]
    if kind == "box":
        bpy.ops.mesh.primitive_cube_add(size=1.0)
    elif kind == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.5, depth=1.0)
    elif kind == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.5)
    else:
        raise ValueError(f"未知图元 {kind}")
    ob = bpy.context.active_object
    ob.name = p["name"]
    ob.location = p["location"]
    ob.rotation_mode = "XYZ"
    ob.rotation_euler = p["rotation_euler"]
    ob.scale = p["dimensions"]                 # 单位图元 × 尺寸（box 边长 1；圆柱 / 球直径 1）
    ob.data.materials.append(mats[p["material"]])
    if kind != "box":
        bpy.ops.object.shade_smooth()
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    _collection(_group(p["name"])).objects.link(ob)
    return ob


def _camera_and_lights(height: float) -> None:
    cam = bpy.data.cameras.new("产品视角")
    cam.lens = 50
    co = bpy.data.objects.new("产品视角", cam)
    bpy.context.scene.collection.objects.link(co)
    co.location = (2.2, -1.8, height * 0.9)
    target = (0.0, 0.0, height * 0.5)
    d = [target[i] - co.location[i] for i in range(3)]
    co.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0.0, math.atan2(d[1], d[0]) + math.pi / 2)
    bpy.context.scene.camera = co
    for name, loc, energy in (("主光", (2, -2, 3), 800), ("补光", (-2, 1, 2), 300), ("背光", (0, 2.5, 2.5), 400)):
        L = bpy.data.lights.new(name, "AREA")
        L.energy = energy
        L.size = 1.5
        lo = bpy.data.objects.new(name, L)
        lo.location = loc
        lo.rotation_euler = (math.atan2(math.hypot(loc[0], loc[1]), loc[2]), 0, math.atan2(loc[1], loc[0]) + math.pi / 2)
        bpy.context.scene.collection.objects.link(lo)
    bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "地面"
    floor.data.materials.append(_material("floor", [0.6, 0.6, 0.62]))


def main() -> None:
    a = _args()
    params = json.loads(Path(a["params"]).read_text(encoding="utf-8"))
    _clear()
    mats = {k: _material(k, v) for k, v in params["materials"].items()}
    top = 0.0
    for p in params["primitives"]:
        _primitive(p, mats)
        top = max(top, p["location"][2] + p["dimensions"][2] / 2)
    _camera_and_lights(top)
    sc = bpy.context.scene
    sc["robot_name"] = params["name"]
    sc["robot_revision"] = params["revision"]
    Path(a["blend"]).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(a["blend"]).resolve()))
    print(f"已保存 {a['blend']}（{len(params['primitives'])} 个部件，revision {params['revision']}）")
    if a["glb"]:
        bpy.ops.export_scene.gltf(filepath=str(Path(a["glb"]).resolve()), export_format="GLB")
        print(f"已导出 {a['glb']}")
    if a["render"]:
        sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {
            e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
        sc.render.resolution_x, sc.render.resolution_y = 1280, 960
        sc.render.filepath = str(Path(a["render"]).resolve())
        bpy.ops.render.render(write_still=True)
        print(f"已渲染 {a['render']}")


if __name__ == "__main__":
    main()
