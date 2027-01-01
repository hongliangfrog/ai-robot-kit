"""
R5 审计（Blender 内运行，需先生成 .blend）：
  1. 同连杆静态干涉：R5 新增零件与同一刚体内其它零件的三角面相交（主干涉检查不查同连杆）
  2. 硬限位有效性：关节转到 软限位±(3°+1.5°) 时，挡块必须碰到限位块/缓冲垫

    blender -b WDH1_wheeled_humanoid.blend -P tools/r5_audit.py
输出 WDH1_r5_audit.txt
"""
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import wdh1_eng as eng  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

SKIP = {"Cables", "Labels"}
# 设计上就贴合/嵌入的零件对（名称片段），不算问题
ALLOW = [
    ("_washers", ""), ("_screws", ""), ("_socket", ""),
    ("_stop_", "_housing"), ("_stop_", "_cooling_fins"),
    ("_cooling_fins", "_housing"),
    ("battery_holder", "battery_cells"), ("battery_thermal_pad", "battery_case"),
    ("battery_thermal_pad", "battery_cells"), ("battery_ntc", ""),
    ("_tactile_", "_phalanx"), ("_finger_ears", "_pin"),
    ("_steer_shaft", "_fork"), ("_steer_key", "_steer_shaft"),
    ("_steer_locknut", "_steer_shaft"),
    # 以下为"设计上穿过 / 嵌入"，网格未开孔：
    ("_circlip", "_idler_pin_ext"),            # 挡圈卡在销轴槽内
    ("_drive_nuts", "_actuator_rods"),         # 螺母套在丝杠上
    ("lift_limit_switches", "lift_limit_switch_brackets"),   # 开关螺纹穿过支架
    ("lift_screw_stub", "lift_bearing_blocks"),              # 轴端穿过轴承座
    ("lift_screw_locknut", "lift_screw_stub"),               # 锁紧螺母旋在轴端
    ("battery_vent_valve", "battery_case"),    # 透气阀装在箱壁孔内
    ("_wheel_brake_coil", "_wheel_brake"),     # 线圈嵌在制动器定子内
    ("_finger_ears", "_palm_"),                # 耳板与掌架底板一体
    ("_tactile_fpc", "_tip_pad"),              # 硅胶垫包覆 FPC
    ("torso_exhaust_chimneys", "torso_frame"),  # 烟囱穿过隔板 / 肩梁开口
    ("base_rear_exhaust_grille", "base_shell_skirt"),   # 格栅为围板上的槽（同侧面格栅）
    # 装饰外壳网格粗略（肩罩球、躯干椭圆柱），需在 CAD 中修剪让位：
    ("shoulder_mount_", "_shoulder_cap"), ("shoulder_mount_", "torso_shell"),
    ("stereo_cam_brackets", "head_visor"),    # 面罩为整椭球，后半球是虚拟面
]


def allowed(a, b):
    for x, y in ALLOW:
        if (x in a and y in b) or (x in b and y in a):
            return True
    return False


SHRINK = 0.0003   # 顶点沿法线内缩 0.3 mm：贴合面（接触）不报，只报穿透 > 0.6 mm


def tree(r):
    co, tri = r["co"], r["tri"]
    fn = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
    vn = np.zeros_like(co)
    for k in range(3):
        np.add.at(vn, tri[:, k], fn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.where(ln == 0, 1, ln)
    co = co - vn * SHRINK
    return BVHTree.FromPolygons(co.tolist(), tri.tolist(), all_triangles=True)


def static_check(recs, f):
    by_link = {}
    for r in recs:
        if r["coll"] in SKIP or r["flex"]:
            continue
        by_link.setdefault(eng._link_name(r["link"]), []).append(r)
    cache, hits = {}, []
    for ln, rs in by_link.items():
        new = [r for r in rs if r["ob"].get("wdh_r5")]
        for a in new:
            amin, amax = a["co"].min(0), a["co"].max(0)
            for b in rs:
                if b is a or (b["ob"].get("wdh_r5") and b["name"] < a["name"]):
                    continue
                bmin, bmax = b["co"].min(0), b["co"].max(0)
                if (amin > bmax).any() or (amax < bmin).any():
                    continue
                if allowed(a["name"], b["name"]):
                    continue
                ta = cache.setdefault(a["name"], tree(a))
                tb = cache.setdefault(b["name"], tree(b))
                n = len(ta.overlap(tb))
                if n:
                    hits.append((n, ln, a["ob"]["wdh_r5"], a["name"], b["name"]))
    hits.sort(reverse=True)
    f.write(f"== 同连杆静态干涉（R5 新增件）: {len(hits)} 对 ==\n")
    for n, ln, cid, a, b in hits:
        f.write(f"  [{n:5d}] {cid:5s} {ln}: {a} <-> {b}\n")
    return len(hits)


def stop_check(f):
    """把关节推到硬限位外 1.5°（关闭限位约束），挡块应与限位块/缓冲垫相交。"""
    dg = bpy.context.evaluated_depsgraph_get()
    bad = 0
    f.write("\n== 硬限位有效性（超出软限位 4.5° 时挡块应接触）==\n")
    for dog in [o for o in bpy.data.objects if o.name.endswith("_stop_dog")]:
        jn = dog.name[:-9]
        j = bpy.data.objects[jn]
        rule = eng.joint_rule(jn)
        i = "XYZ".index(rule[2])
        con = j.constraints.get("JointLimit")
        if con:
            con.mute = True
        r0 = j.rotation_euler[i]
        res = []
        for lim in (rule[4] + 4.5, rule[3] - 4.5, rule[4] - 1.0, rule[3] + 1.0):
            j.rotation_euler[i] = math.radians(lim)
            bpy.context.view_layer.update()
            d = eng._mesh_arrays(dog, dg)
            touch = False
            for nm in (jn + "_stop_block", jn + "_stop_pads"):
                co, tri = eng._mesh_arrays(bpy.data.objects[nm], dg)
                t1 = BVHTree.FromPolygons(d[0].tolist(), d[1].tolist(), all_triangles=True)
                t2 = BVHTree.FromPolygons(co.tolist(), tri.tolist(), all_triangles=True)
                touch = touch or bool(t1.overlap(t2))
            res.append(touch)
        j.rotation_euler[i] = r0
        if con:
            con.mute = False
        ok = res[0] and res[1] and not res[2] and not res[3]
        bad += not ok
        f.write(f"  {'OK ' if ok else 'BAD'} {jn:28s} 超上限:{res[0]!s:5} 超下限:{res[1]!s:5}"
                f" 行程内(上):{res[2]!s:5} 行程内(下):{res[3]!s:5}\n")
    bpy.context.view_layer.update()
    return bad


def main():
    path = os.path.join(HERE, "WDH1_r5_audit.txt")
    with open(path, "w", encoding="utf-8") as f:
        n1 = static_check(eng.collect(), f)
        n2 = stop_check(f)
    print(f"[R5 audit] 静态干涉 {n1} 对，硬限位异常 {n2} 个 → {path}")


main()
