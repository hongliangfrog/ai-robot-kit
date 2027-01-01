"""调试：打印指定物体在某参考物体坐标系下的包围盒（mm）。
    blender -b WDH1_wheeled_humanoid.blend -P tools/probe.py -- 参考物体 物体1 物体2 ...
"""
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
ref = bpy.data.objects[args[0]]
Mi = ref.matrix_world.inverted()
dg = bpy.context.evaluated_depsgraph_get()
for nm in args[1:]:
    ob = bpy.data.objects.get(nm)
    if ob is None:
        print(f"PROBE {nm}: 不存在")
        continue
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    pts = [Mi @ (ev.matrix_world @ v.co) for v in me.vertices]
    ev.to_mesh_clear()
    mn = Vector([min(p[i] for p in pts) for i in range(3)]) * 1000
    mx = Vector([max(p[i] for p in pts) for i in range(3)]) * 1000
    print(f"PROBE {nm:36s} x {mn.x:8.1f} ~ {mx.x:8.1f}  y {mn.y:8.1f} ~ {mx.y:8.1f}"
          f"  z {mn.z:8.1f} ~ {mx.z:8.1f}")
