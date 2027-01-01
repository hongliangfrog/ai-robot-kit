"""
WDH-1 工程数据模块：材料规格、质量属性、BOM、关节规格与限位、干涉检查、
URDF/STL/GLB 导出、爆炸图、三视图。由 build_robot.py 调用，不单独运行。
"""
import bpy
import csv
import datetime
import json
import math
import os
import re
import struct

import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

# ---------------------------------------------------------------------------
# 材料规格库: key -> (牌号, 工艺, 表面处理, 密度 kg/m3, 等效壁厚 m 或 None)
# 等效壁厚用于把实心外观网格折算为薄壁件质量（注塑壳体、波纹管等）
# ---------------------------------------------------------------------------
MATERIAL_SPEC = {
    "alu":          ("6061-T6", "CNC 加工", "阳极氧化 本色", 2700, None),
    "alu_dark":     ("6061-T6", "CNC 加工", "硬质阳极氧化 黑", 2700, None),
    "steel":        ("GCr15 / 40Cr", "车削+磨削", "调质 / 淬火", 7850, None),
    "steel_dark":   ("40Cr / 硅钢片 B20AT", "冲压叠片 / 车削", "发黑", 7700, None),
    "copper":       ("T2 漆包线", "绕线", "浸漆 (含槽满率折算)", 6000, None),
    "magnet":       ("NdFeB N52SH", "烧结+线切割", "镀镍", 7500, None),
    "pcb":          ("FR-4 4层 1.6mm", "SMT", "三防漆", 1900, None),
    "chip":         ("环氧封装", "外购", "-", 2000, None),
    "rubber":       ("PU / TPU 邵A90", "浇注 / 注塑", "-", 1200, None),
    "carbon":       ("T700 碳纤维", "卷管", "清漆", 1550, None),
    "black":        ("PA66-GF30", "注塑", "黑色", 1350, None),
    "orange":       ("PC/ABS", "注塑", "橙色", 1150, None),
    "yellow":       ("PC/ABS / 弹簧钢", "注塑 / 卷簧", "黄色", 1150, None),
    "red":          ("PC/ABS", "注塑", "红色", 1150, None),
    "cell":         ("18650 NCM 3.5Ah", "外购", "-", 2600, None),
    "nickel":       ("纯镍带 0.15mm", "冲压+点焊", "-", 8900, None),
    "cable_black":  ("硅胶线 / 屏蔽双绞线", "线束加工", "-", 2500, None),
    "cable_red":    ("硅胶线 8AWG", "线束加工", "-", 2500, None),
    "cable_orange": ("高柔拖链线", "线束加工", "-", 2500, None),
    "shell":        ("PC/ABS", "注塑 壁厚 2.5mm", "喷涂 哑光白 + 软触感", 1150, 0.0025),
    "shell_metal":  ("ADC12", "压铸", "喷砂 + 阳极氧化", 2700, 0.003),
    "bellows":      ("EPDM", "吹塑", "-", 1100, 0.0015),
    "glass":        ("PC 光学级", "注塑", "硬化 + 增透膜", 1200, 0.002),
    "led_blue":     ("PC 导光条", "注塑", "-", 1200, None),
    "led_white":    ("PC 导光条", "注塑", "-", 1200, None),
    "led_green":    ("PC 导光条", "注塑", "-", 1200, None),
    "cable_yellow": ("安全回路双通道线", "线束加工", "-", 2500, None),
    "gold":         ("C17200 铍铜", "冲压", "镀金 0.8μm", 8300, None),
    "oled":         ("柔性 OLED 模组", "外购", "-", 1800, None),
    "screen":       ("TFT-LCD + 电容触摸", "外购", "钢化玻璃盖板", 2500, None),
}
DEFAULT_SPEC = ("-", "-", "-", 1500, None)

EXCLUDE_COLLS = {"Joints", "Helpers", "Scene", "Accessories", "Environment"}

SUBSYSTEMS = [  # (正则, 代码, 名称)，按顺序匹配
    (r"^WJ-", "ACT", "关节模组"),
    (r"^arm_[LR*]_hand", "HND", "灵巧手"),
    (r"^arm_[LR*]_", "ARM", "7 自由度手臂"),
    (r"^swerve_", "WHL", "舵轮模组"),
    (r"^battery_", "BAT", "电池包"),
    (r"^lift_", "LFT", "升降立柱"),
    (r"^(waist|torso|chest|compute|arm_driver|speaker|imu|net_5g|antennas|spine|"
     r"hmi_|shoulder_mount)",
     "TRS", "腰部与躯干"),
    (r"^(neck|head|stereo|depth_cam|eye_|mic_|face_)", "HED", "头颈"),
    (r"^harness_", "HRN", "线束与接插件"),
    (r"^acc_", "ACC", "配套设备"),
    (r".*", "CHS", "底盘"),
]

SPEC_RULES = [  # (正则, 规格说明)
    (r"^battery_cells$", "18650 3.5Ah 10A，13S14P 共 182 颗"),
    (r"^battery_bms", "BMS 13S 150A，CAN 通讯"),
    (r"^lidar_\*_body$", "2D 360° 激光雷达 30 m / 20 Hz"),
    (r"(base_depth_cam|chest_cam|^depth_cam)$", "RGB-D 深度相机 (D435 级)"),
    (r"^stereo_cam_bar$", "双目全局快门相机 基线 70 mm"),
    (r"_wrist_cam$", "腕部相机 1080p 广角"),
    (r"^compute_module$", "边缘计算模组 (Jetson AGX Orin 级)"),
    (r"^main_contactor$", "直流接触器 80 V / 150 A"),
    (r"^dcdc_module$", "DC-DC 48 V→24/12 V 600 W"),
    (r"_(wave_gen|flexspline|circspline|teeth)$", "谐波减速器 (CSF 系列等效)"),
    (r"_xrb_", "交叉滚子轴承"),
    (r"_(stator|windings|rotor|magnets)$", "无框力矩电机"),
    (r"_encoder_", "双编码器 19 位 (电机侧 + 输出侧)"),
    (r"_brake", "24 V 失电制动器"),
    (r"_connectors$", "动力 XT30 + EtherCAT M8 接插件"),
    (r"^lift_ballscrew", "滚珠丝杠 φ16 导程 5 C5"),
    (r"^lift_rails$", "直线导轨 MGN15H"),
    (r"^lift_motor$", "伺服电机 400 W + 抱闸"),
    (r"_tire$", "PU 轮胎 邵A90 φ170"),
    (r"_ft_", "六维力/力矩传感器 ±200 N / ±8 Nm"),
    (r"^imu$", "9 轴 IMU"),
    (r"^net_5g_module$", "5G / Wi-Fi 6 模组"),
    (r"^estop", "急停开关 IEC 60947-5-5"),
    (r"fan", "直流风扇 24 V"),
    (r"_linear_actuators$", "微型直线驱动器 ×5"),
    (r"_spring_", "压缩弹簧 60Si2Mn"),
]

# 关节规格: (正则, 类型, 局部轴, 下限, 上限, 额定力矩 Nm/推力 N, 速度 rad/s|m/s)
# 角度单位度，平移单位米
JOINT_RULES = [
    (r"^swerve_\w+_steer$", "revolute", "Z", -180, 180, 20, 6.0),
    (r"^swerve_\w+_wheel$", "continuous", "Y", None, None, 30, 25.0),
    (r"^lift$", "prismatic", "Z", -0.09, 0.16, 1500, 0.25),
    (r"^waist_yaw$", "revolute", "Z", -170, 170, 200, 2.0),
    (r"^waist_pitch$", "revolute", "Y", -15, 60, 300, 1.5),
    (r"^arm_[LR]_J1_", "revolute", "Y", -170, 170, 120, 3.0),
    (r"^arm_L_J2_", "revolute", "X", -15, 120, 120, 3.0),
    (r"^arm_R_J2_", "revolute", "X", -120, 15, 120, 3.0),
    (r"^arm_[LR]_J3_", "revolute", "Z", -170, 170, 60, 3.5),
    (r"^arm_[LR]_J4_", "revolute", "Y", -120, 5, 60, 3.5),
    (r"^arm_[LR]_J5_", "revolute", "Z", -170, 170, 25, 4.0),
    (r"^arm_[LR]_J6_", "revolute", "Y", -95, 95, 25, 4.0),
    (r"^arm_[LR]_J7_", "revolute", "Z", -170, 170, 12, 5.0),
    (r"^arm_L_hand_(finger\d|thumb)_j\d$", "revolute", "X", -100, 5, 1.5, 6.0),
    (r"^arm_R_hand_(finger\d|thumb)_j\d$", "revolute", "X", -5, 100, 1.5, 6.0),
    (r"^arm_[LR]_hand_thumb_rot$", "revolute", "Z", -60, 60, 0.8, 4.0),   # R5 对掌
    (r"^neck_yaw$", "revolute", "Z", -90, 90, 8, 3.0),
    (r"^neck_pitch$", "revolute", "Y", -30, 45, 8, 3.0),
]


MIMIC_RE = re.compile(r"^(arm_[LR]_hand)_(finger\d|thumb)_j(\d)$")


def _clean(name):
    return re.sub(r"\.\d{3}$", "", name)


def normalize(name):
    """左右/四角对称件归一化为同一物料。"""
    n = _clean(name)
    n = re.sub(r"_(L|R)(?=_|$)", "_*", n)
    n = re.sub(r"_(FL|FR|RL|RR)(?=_|$)", "_*", n)
    n = re.sub(r"^(lidar|base_fan_blades|base_fan)_\d", r"\1_*", n)
    n = re.sub(r"_(damper|spring)_-?1$", r"_\1_*", n)
    return n


def subsystem(nname):
    for rx, code, label in SUBSYSTEMS:
        if re.search(rx, nname):
            return code, label
    return "CHS", "底盘"


def spec_of(ob, nname):
    if "wdh_spec" in ob:
        return str(ob["wdh_spec"])
    for rx, sp in SPEC_RULES:
        if re.search(rx, nname):
            return sp
    return ""


def joint_rule(name):
    for rule in JOINT_RULES:
        if re.search(rule[0], _clean(name)):
            return rule
    return None


def in_coll(ob, cname):
    return any(c.name == cname for c in ob.users_collection)


def coll_of(ob):
    return ob.users_collection[0].name if ob.users_collection else ""


def link_of(ob):
    """最近的关节祖先（含自身），即该物体所属刚体连杆。"""
    p = ob
    while p is not None:
        if in_coll(p, "Joints"):
            return p
        p = p.parent
    return None


def assembly_of(ob):
    p = ob.parent
    while p is not None:
        n = _clean(p.name)
        if n.endswith("_frame"):
            return normalize(n[:-6])
        p = p.parent
    return "-"


def _mat_key(ob):
    m = ob.active_material
    return _clean(m.name) if m else ""


# ---------------------------------------------------------------------------
# 网格与质量属性
# ---------------------------------------------------------------------------
def _mesh_arrays(ob, dg):
    ev = ob.evaluated_get(dg)
    try:
        me = ev.to_mesh()
    except RuntimeError:
        return None, None
    if me is None:
        return None, None
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    if nv == 0 or nt == 0:
        ev.to_mesh_clear()
        return None, None
    co = np.empty(nv * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    tri = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    ev.to_mesh_clear()
    mw = np.array(ev.matrix_world, dtype=np.float64)
    co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    return co, tri.reshape(-1, 3)


def _vol_area(co, tri):
    v0, v1, v2 = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    vol = abs(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6.0
    area = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum() / 2.0
    return float(vol), float(area)


def _curve_length(ob):
    if ob.type != "CURVE":
        return 0.0
    total = 0.0
    for sp in ob.data.splines:
        pts = [p.co.xyz for p in sp.points] if sp.type == "POLY" else \
              [p.co for p in sp.bezier_points]
        for a, b in zip(pts, pts[1:]):
            total += (b - a).length
        if sp.use_cyclic_u and len(pts) > 2:
            total += (pts[0] - pts[-1]).length
    return total


def collect(dg=None, only=None):
    """收集 BOM 范围内所有零件的几何与质量数据。
    only: 只收集该集合（如 "Accessories" 配套设备），默认收集整机。"""
    bpy.context.view_layer.update()
    dg = dg or bpy.context.evaluated_depsgraph_get()
    recs = []
    for ob in bpy.data.objects:
        if ob.type not in {"MESH", "CURVE", "FONT"}:
            continue
        cn = coll_of(ob)
        if only is not None:
            if cn != only:
                continue
        elif cn in EXCLUDE_COLLS:
            continue
        if ob.get("wdh_bom_skip"):
            continue
        co, tri = _mesh_arrays(ob, dg)
        if co is None:
            continue
        vol, area = _vol_area(co, tri)
        mk = _mat_key(ob)
        grade, proc, finish, rho, wall = MATERIAL_SPEC.get(mk, DEFAULT_SPEC)
        eff = min(vol, area * wall) if wall else vol
        grp = ob.get("wdh_group")
        nname = str(grp) if grp else normalize(ob.name)
        code = "ACT" if ob.get("wdh_act") else subsystem(nname)[0]
        recs.append(dict(
            ob=ob, name=_clean(ob.name), nname=nname, coll=cn, mat=mk,
            vol=vol, area=area, mass=eff * rho, center=co.mean(axis=0),
            co=co, tri=tri, sub=code,
            asm=str(ob["wdh_act"]) if ob.get("wdh_act") else
            normalize(_link_name(link_of(ob))),
            iface=set(filter(None, str(ob.get("wdh_iface", "")).split(","))),
            flex=bool(ob.get("wdh_flex")), stop=bool(ob.get("wdh_stop")),
            qty=int(ob.get("wdh_qty", 1)), spec=spec_of(ob, nname),
            length=_curve_length(ob), link=link_of(ob),
            dims=tuple(ob.dimensions),
        ))
    return recs


def category(r):
    sp, cn, n = r["spec"], r["coll"], r["nname"]
    if sp.startswith("ISO"):
        return "标准件 STD"
    if cn == "Cables":
        return "线束 HARNESS"
    if cn == "Labels":
        return "标签 LABEL"
    if r["mat"] == "pcb":
        return "PCBA"
    if cn in ("Electronics", "Sensors"):
        return "外购 BUY"
    if cn == "Actuators":
        if re.search(r"_(output_flange|endcap)$", n):
            return "自制 MAKE"
        return "外购 BUY"
    if r["mat"] == "rubber" or "_spring_" in n:
        return "外购 BUY"
    return "自制 MAKE"


# ---------------------------------------------------------------------------
# BOM / 汇总
# ---------------------------------------------------------------------------
def write_bom(recs, path):
    groups = {}
    for r in recs:
        groups.setdefault(r["nname"], []).append(r)
    rows = []
    for nname, rs in groups.items():
        r0 = rs[0]
        qty = sum(r["qty"] for r in rs)
        total = sum(r["mass"] for r in rs)
        grade, proc, finish, rho, _ = MATERIAL_SPEC.get(r0["mat"], DEFAULT_SPEC)
        rows.append(dict(
            sub=r0["sub"], asm=r0["asm"], name=nname, cat=category(r0), qty=qty,
            spec=r0["spec"], mat=r0["mat"], grade=grade, proc=proc, finish=finish,
            unit_g=total / qty * 1000, total_g=total * 1000,
            dims="x".join(f"{d * 1000:.0f}" for d in r0["dims"]),
            length=r0["length"] * 1000,
        ))
    order = [s[1] for s in SUBSYSTEMS]
    rows.sort(key=lambda x: (order.index(x["sub"]), x["asm"], x["name"]))
    seq = {}
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["物料编码", "子系统", "所属组件", "零件名", "类别", "数量",
                    "规格", "材料键", "牌号", "工艺", "表面处理",
                    "单件质量(g)", "合计质量(g)", "包络尺寸(mm)", "线长(mm)"])
        for x in rows:
            seq[x["sub"]] = seq.get(x["sub"], 0) + 1
            pn = f"WDH1-{x['sub']}-{seq[x['sub']]:04d}"
            w.writerow([pn, x["sub"], x["asm"], x["name"], x["cat"], x["qty"],
                        x["spec"], x["mat"], x["grade"], x["proc"], x["finish"],
                        f"{x['unit_g']:.1f}", f"{x['total_g']:.1f}", x["dims"],
                        f"{x['length']:.0f}" if x["length"] else ""])
    return len(rows)


def write_actuators_csv(path, models):
    """关节模组型号用量表。models: 型号 -> (R, L, 额定, 峰值, 减速比, rpm)"""
    use = {}
    for ob in bpy.data.objects:
        m = ob.get("wdh_act_model")
        if m:
            use.setdefault(str(m), []).append(str(ob.get("wdh_drives", _clean(ob.name))))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["型号", "外径(mm)", "长度(mm)", "额定力矩(Nm)", "峰值力矩(Nm)",
                    "减速比", "额定转速(rpm)", "用量", "使用关节"])
        for m, (R, L, tn, tp, ratio, rpm) in models.items():
            js = sorted(use.get(m, []))
            w.writerow([m, f"{2 * R * 1000:.0f}", f"{L * 1000:.0f}", tn, tp, ratio,
                        rpm, len(js), " ".join(js)])
    return {m: len(v) for m, v in use.items()}


def joint_objects():
    out = []
    for ob in bpy.data.objects:
        if in_coll(ob, "Joints") and joint_rule(ob.name):
            out.append(ob)
    return out


def joint_value(ob, rule):
    i = "XYZ".index(rule[2])
    if rule[1] == "prismatic":
        return ob.location[i] - float(ob.get("wdh_zero", 0.0))
    return math.degrees(ob.rotation_euler[i])


def write_summary(recs, path, n_unique):
    total = sum(r["mass"] for r in recs)
    cog = sum(r["mass"] * r["center"] for r in recs) / max(total, 1e-9)
    allco = np.concatenate([r["co"] for r in recs])
    mn, mx = allco.min(axis=0), allco.max(axis=0)
    sub = {}
    for r in recs:
        label = dict((c, l) for _, c, l in SUBSYSTEMS)[r["sub"]]
        key = f"{r['sub']} {label}"
        sub[key] = sub.get(key, 0.0) + r["mass"]
    dof = {}
    for ob in joint_objects():
        t = joint_rule(ob.name)[1]
        dof[t] = dof.get(t, 0) + 1
    data = {
        "model": "WDH-1 轮式双臂人形机器人",
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "blender": bpy.app.version_string,
        "total_mass_kg": round(total, 2),
        "subsystem_mass_kg": {k: round(v, 3) for k, v in sorted(sub.items())},
        "cog_m": [round(float(c), 4) for c in cog],
        "bbox_m": {"min": [round(float(v), 4) for v in mn],
                   "max": [round(float(v), 4) for v in mx],
                   "size": [round(float(v), 4) for v in (mx - mn)]},
        "unique_parts": n_unique,
        "total_part_objects": len(recs),
        "total_qty": int(sum(r["qty"] for r in recs)),
        "joints_by_type": dof,
        "note": "质量按 网格体积 × 材料密度 估算（薄壁件按 表面积 × 壁厚），误差约 ±20%",
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


# ---------------------------------------------------------------------------
# 关节限位与规格表
# ---------------------------------------------------------------------------
def apply_joint_limits():
    n = 0
    for ob in joint_objects():
        _, jt, ax, lo, hi, _, _ = joint_rule(ob.name)
        i = "XYZ".index(ax)
        a = ax.lower()
        for c in list(ob.constraints):
            ob.constraints.remove(c)
        if jt in ("revolute", "continuous"):
            ob.lock_location = (True, True, True)
            ob.lock_rotation = tuple(k != i for k in range(3))
            if jt == "revolute":
                c = ob.constraints.new("LIMIT_ROTATION")
                c.name = "JointLimit"
                c.owner_space = "LOCAL"
                setattr(c, f"use_limit_{a}", True)
                setattr(c, f"min_{a}", math.radians(lo))
                setattr(c, f"max_{a}", math.radians(hi))
                c.use_transform_limit = True
        else:
            z0 = float(ob.get("wdh_zero", 0.0))
            ob.lock_rotation = (True, True, True)
            ob.lock_location = tuple(k != i for k in range(3))
            c = ob.constraints.new("LIMIT_LOCATION")
            c.name = "JointLimit"
            c.owner_space = "LOCAL"
            setattr(c, f"use_min_{a}", True)
            setattr(c, f"use_max_{a}", True)
            setattr(c, f"min_{a}", z0 + lo)
            setattr(c, f"max_{a}", z0 + hi)
            c.use_transform_limit = True
        n += 1
    return n


def write_joints_csv(path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["关节", "类型", "轴(局部)", "下限", "上限", "单位",
                    "额定力矩/推力", "最大速度", "当前值", "父连杆"])
        for ob in joint_objects():
            _, jt, ax, lo, hi, eff, vel = joint_rule(ob.name)
            unit = "m" if jt == "prismatic" else "deg"
            parent = link_of(ob.parent)
            w.writerow([_clean(ob.name), jt, ax,
                        "" if lo is None else lo, "" if hi is None else hi, unit,
                        f"{eff} {'N' if jt == 'prismatic' else 'Nm'}",
                        f"{vel} {'m/s' if jt == 'prismatic' else 'rad/s'}",
                        f"{joint_value(ob, joint_rule(ob.name)):.3f}",
                        _link_name(parent)])


# ---------------------------------------------------------------------------
# 干涉检查
# ---------------------------------------------------------------------------
def _link_name(j):
    if j is None or joint_rule(j.name) is None:
        return "base_link"
    return _clean(j.name) + "_link"


def _interference_hits(recs, skip_colls=("Cables", "Labels")):
    """返回 (hits, 参与零件数, 包围盒相交对数)。
    规则：同连杆不查；相邻连杆之间，若任一零件被标为该关节的设计接触面(iface)则不报，
    其余相邻连杆零件照查（能发现支架撞壳体这类真实问题）；柔性件不查。"""
    rs = [r for r in recs if r["coll"] not in skip_colls and not r["flex"]]
    links = [_link_name(r["link"]) for r in rs]
    jmap = {}
    for ob in joint_objects():
        a, b = _link_name(ob), _link_name(link_of(ob.parent))
        jmap[(a, b)] = jmap[(b, a)] = _clean(ob.name)
    # 同轴串联关节（如拇指旋转 + 拇指 j0）：孙连杆与祖父连杆也按相邻处理，
    # 用子关节名匹配 iface
    for ob in joint_objects():
        par = link_of(ob.parent)
        if par is not None and par.get("wdh_coaxial"):
            a, b = _link_name(ob), _link_name(link_of(par.parent))
            jmap.setdefault((a, b), _clean(ob.name))
            jmap.setdefault((b, a), _clean(ob.name))
    mins = np.array([r["co"].min(axis=0) for r in rs])
    maxs = np.array([r["co"].max(axis=0) for r in rs])
    ov = np.all((mins[:, None, :] <= maxs[None, :, :]) &
                (maxs[:, None, :] >= mins[None, :, :]), axis=2)
    ii, jj = np.nonzero(np.triu(ov, 1))
    trees, hits = {}, []

    def tree(k):
        if k not in trees:
            trees[k] = BVHTree.FromPolygons(rs[k]["co"].tolist(),
                                            rs[k]["tri"].tolist(),
                                            all_triangles=True)
        return trees[k]

    for a, b in zip(ii.tolist(), jj.tolist()):
        la, lb = links[a], links[b]
        if la == lb:
            continue
        jn = jmap.get((la, lb))
        # 机械限位挡块 / 限位块（R5 P0-2）互相之间始终检查：软件行程内不得接触
        both_stop = rs[a]["stop"] and rs[b]["stop"]
        if jn and not both_stop and (jn in rs[a]["iface"] or jn in rs[b]["iface"]):
            continue
        pairs = tree(a).overlap(tree(b))
        if pairs:
            lo = np.maximum(mins[a], mins[b])
            hi = np.minimum(maxs[a], maxs[b])
            hits.append((la, rs[a]["name"], lb, rs[b]["name"], len(pairs),
                         (hi - lo) * 1000, bool(jn)))
    hits.sort(key=lambda h: -h[4])
    return hits, len(rs), len(ii)


def _write_hits(f, hits):
    for la, na, lb, nb, n, ext, adj in hits:
        tag = "相邻" if adj else "非相邻"
        f.write(f"  [{n:5d} 面片对][{tag}] {la}/{na}  <->  {lb}/{nb}   "
                f"重叠包围盒 {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm\n")
    if not hits:
        f.write("  未发现干涉。\n")


def check_interference(recs, path):
    hits, n, nb = _interference_hits(recs)
    with open(path, "w", encoding="utf-8") as f:
        f.write("WDH-1 干涉检查报告（单姿态）\n")
        f.write(f"生成时间: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"参与检查零件: {n}，包围盒相交对: {nb}，实际干涉对: {len(hits)}\n\n")
        _write_hits(f, hits)
    return len(hits)


def check_poses(poses, set_pose, path, max_list=60):
    """多姿态干涉检查。poses: 名称 -> POSE 覆盖；set_pose(over) 负责摆姿态。"""
    results = []
    for name, over in poses.items():
        set_pose(over)
        recs = collect()
        hits, n, nb = _interference_hits(recs)
        results.append((name, hits, n, nb))
        print(f"[WDH-1] 干涉检查 [{name}]: {len(hits)} 对")
    set_pose({})
    with open(path, "w", encoding="utf-8") as f:
        f.write("WDH-1 多姿态干涉检查报告\n")
        f.write(f"生成时间: {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        f.write("规则: 同连杆不查；相邻连杆跳过设计接触面(输出法兰/U型夹/销轴)；"
                "线缆、标签、柔性件不查\n\n")
        f.write("汇总:\n")
        for name, hits, n, nb in results:
            f.write(f"  {name:<10s} 干涉 {len(hits):4d} 对 (零件 {n}, 包围盒相交 {nb})\n")
        for name, hits, n, nb in results:
            f.write(f"\n== {name} ==\n")
            _write_hits(f, hits[:max_list])
            if len(hits) > max_list:
                f.write(f"  ... 其余 {len(hits) - max_list} 对省略\n")
    return {name: len(h) for name, h, _, _ in results}


# ---------------------------------------------------------------------------
# URDF + STL 导出
# ---------------------------------------------------------------------------
def _write_stl(path, tris):
    tris = tris.astype(np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(ln == 0, 1, ln)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                     ("a", "<u2")])
    rec["n"], rec["v"] = n, tris
    with open(path, "wb") as f:
        f.write(b"WDH-1 binary STL".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def _fmt(v):
    return " ".join(f"{float(x):.6g}" for x in v)


def _zero_frame(j):
    """关节零位时的子连杆坐标系（世界）。"""
    rule = joint_rule(j.name)
    mw = j.matrix_world.copy()
    if rule is None:
        return mw
    basis = j.matrix_basis.copy()
    loc0 = j.location.copy()
    if rule[1] == "prismatic":
        i = "XYZ".index(rule[2])
        loc0[i] = float(j.get("wdh_zero", 0.0))
    return mw @ basis.inverted() @ Matrix.Translation(loc0)


def export_urdf(recs, out_dir, robot="WDH1"):
    mesh_dir = os.path.join(out_dir, "meshes")
    os.makedirs(mesh_dir, exist_ok=True)
    by_link = {}
    for r in recs:
        by_link.setdefault(_link_name(r["link"]), []).append(r)
    frames = {"base_link": Matrix.Identity(4)}
    joints = joint_objects()
    for j in joints:
        frames[_link_name(j)] = j.matrix_world.copy()

    lines = ['<?xml version="1.0"?>',
             f'<robot name="{robot}">',
             "  <!-- 由 build_robot.py 生成；惯性为 体积×密度 + 包围盒近似 -->"]
    for ln, F in frames.items():
        rs = by_link.get(ln, [])
        Finv = np.array(F.inverted(), dtype=np.float64)
        mass = max(sum(r["mass"] for r in rs), 1e-3)
        if rs:
            pts = [r["co"] @ Finv[:3, :3].T + Finv[:3, 3] for r in rs]
            allp = np.concatenate(pts)
            com = sum(r["mass"] * (r["center"] @ Finv[:3, :3].T + Finv[:3, 3])
                      for r in rs) / max(sum(r["mass"] for r in rs), 1e-9)
            mn, mx = allp.min(axis=0), allp.max(axis=0)
            tris = np.concatenate([p[r["tri"]] for p, r in zip(pts, rs)])
            _write_stl(os.path.join(mesh_dir, ln + ".stl"), tris)
        else:
            com, mn, mx = np.zeros(3), -np.ones(3) * 0.005, np.ones(3) * 0.005
        d = np.maximum(mx - mn, 1e-3)
        ixx = mass * (d[1] ** 2 + d[2] ** 2) / 12
        iyy = mass * (d[0] ** 2 + d[2] ** 2) / 12
        izz = mass * (d[0] ** 2 + d[1] ** 2) / 12
        c = (mn + mx) / 2
        lines += [f'  <link name="{ln}">',
                  "    <inertial>",
                  f'      <origin xyz="{_fmt(com)}" rpy="0 0 0"/>',
                  f'      <mass value="{mass:.5g}"/>',
                  f'      <inertia ixx="{ixx:.4g}" ixy="0" ixz="0" iyy="{iyy:.4g}"'
                  f' iyz="0" izz="{izz:.4g}"/>',
                  "    </inertial>"]
        if rs:
            lines += ["    <visual>",
                      f'      <geometry><mesh filename="meshes/{ln}.stl"/></geometry>',
                      "    </visual>",
                      "    <collision>",
                      f'      <origin xyz="{_fmt(c)}" rpy="0 0 0"/>',
                      f'      <geometry><box size="{_fmt(d)}"/></geometry>',
                      "    </collision>"]
        lines.append("  </link>")

    for j in joints:
        _, jt, ax, lo, hi, eff, vel = joint_rule(j.name)
        parent = _link_name(link_of(j.parent))
        O = frames[parent].inverted() @ _zero_frame(j)
        axis = {"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}[ax]
        lines += [f'  <joint name="{_clean(j.name)}" type="{jt}">',
                  f'    <parent link="{parent}"/>',
                  f'    <child link="{_link_name(j)}"/>',
                  f'    <origin xyz="{_fmt(O.to_translation())}" '
                  f'rpy="{_fmt(O.to_euler("XYZ"))}"/>',
                  f'    <axis xyz="{axis}"/>']
        if jt == "revolute":
            lines.append(f'    <limit lower="{math.radians(lo):.5f}" '
                         f'upper="{math.radians(hi):.5f}" effort="{eff}" '
                         f'velocity="{vel}"/>')
        elif jt == "prismatic":
            lines.append(f'    <limit lower="{lo}" upper="{hi}" effort="{eff}" '
                         f'velocity="{vel}"/>')
        else:
            lines.append(f'    <limit effort="{eff}" velocity="{vel}"/>')
        gm = re.match(r"^(arm_[LR]_hand)_grip_b$", _clean(j.name))
        if gm:      # R45：夹爪 b 指镜像跟随 a 指
            lines.append(f'    <mimic joint="{gm.group(1)}_grip_a" multiplier="-1" offset="0"/>')
        mm = MIMIC_RE.match(_clean(j.name))
        if mm and mm.group(3) != "0":
            # R5：腱绳耦合，每根手指 j1/j2 随 j0 按固定比例运动（与建模 curl 系数一致）
            ratio = 1.0 + 0.3 * int(mm.group(3))
            lines.append(f'    <mimic joint="{mm.group(1)}_{mm.group(2)}_j0" '
                         f'multiplier="{ratio:.2f}" offset="0"/>')
        lines.append("  </joint>")
    lines.append("</robot>")
    path = os.path.join(out_dir, robot + ".urdf")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path, len(frames), len(joints)


def export_glb(path):
    try:
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB",
                                  export_apply=True)
        return True
    except Exception as e:  # 不同版本参数差异
        print(f"[WDH-1] GLB 导出失败: {e}")
        return False


# ---------------------------------------------------------------------------
# 爆炸图 / 三视图
# ---------------------------------------------------------------------------
def explode(recs, dist=0.12, colls=("Shell", "Labels")):
    """外壳沿"连杆原点→零件中心"方向外移，返回原始矩阵用于恢复。"""
    saved = {}
    for r in recs:
        if r["coll"] not in colls:
            continue
        ob = r["ob"]
        origin = (r["link"].matrix_world.to_translation()
                  if r["link"] else Vector((0, 0, 0)))
        d = Vector(r["center"].tolist()) - origin
        if d.length < 0.01:
            d = ob.matrix_world.to_3x3() @ Vector((0, 0, 1))
            d.normalize()
            shift = d * dist
        else:
            shift = d.normalized() * dist + d * 0.5
        saved[ob.name] = ob.matrix_world.copy()
        ob.matrix_world = Matrix.Translation(shift) @ ob.matrix_world
    bpy.context.view_layer.update()
    return saved


def restore(saved):
    for name, m in saved.items():
        bpy.data.objects[name].matrix_world = m
    bpy.context.view_layer.update()


def render_section(out_dir, coll_name="Scene", ortho=2.4, center_z=0.95):
    """R5：XZ 中面剖视图。对所有零件加布尔差集（切掉 y > 0 一半），正交侧视渲染。
    只在渲染时临时加修改器，渲染后移除。"""
    sc = bpy.context.scene
    cut = bpy.data.objects.new("SectionCutter", bpy.data.meshes.new("SectionCutter"))
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0,
                          matrix=Matrix.Translation((0, 1.5, 1.0)) @
                          Matrix.Diagonal((4.0, 3.0, 4.0, 1.0)))
    bm.to_mesh(cut.data)
    bm.free()
    bpy.data.collections[coll_name].objects.link(cut)
    cut.hide_render = True
    cut.display_type = "WIRE"
    mods = []
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob is cut or coll_of(ob) in EXCLUDE_COLLS:
            continue
        if ob.name == "floor":
            continue
        md = ob.modifiers.new("Section", "BOOLEAN")
        md.operation, md.object = "DIFFERENCE", cut
        if hasattr(md, "solver"):   # 快速求解器：Blender 4.2+ 叫 FLOAT，更早叫 FAST
            ids = {i.identifier for i in md.bl_rna.properties["solver"].enum_items}
            for s in ("FLOAT", "FAST"):
                if s in ids:
                    md.solver = s
                    break
        mods.append((ob, md))
    # 外壳在剖视图中不透明更清楚
    shell = bpy.data.materials.get("shell")
    old_alpha = None
    if shell and shell.node_tree:
        b = shell.node_tree.nodes.get("Principled BSDF")
        if b and "Alpha" in b.inputs:
            old_alpha = b.inputs["Alpha"].default_value
            b.inputs["Alpha"].default_value = 1.0
    cd = bpy.data.cameras.new("View_section")
    cd.type, cd.ortho_scale = "ORTHO", ortho
    cam = bpy.data.objects.new("View_section", cd)
    bpy.data.collections[coll_name].objects.link(cam)
    cam.location = (0.15, 4.0, center_z)          # 从 +Y 看剖面
    cam.rotation_euler = (math.radians(90), 0, math.radians(180))
    old_cam, old_path = sc.camera, sc.render.filepath
    sc.camera = cam
    p = os.path.join(out_dir, "WDH1_view_section.png")
    sc.render.filepath = p
    try:
        bpy.ops.render.render(write_still=True)
    except Exception as e:
        print(f"[WDH-1] 剖视图渲染失败: {e}")
        p = None
    sc.camera, sc.render.filepath = old_cam, old_path
    for ob, md in mods:
        ob.modifiers.remove(md)
    if old_alpha is not None:
        shell.node_tree.nodes.get("Principled BSDF").inputs["Alpha"].default_value = old_alpha
    bpy.data.objects.remove(cut, do_unlink=True)
    bpy.data.objects.remove(cam, do_unlink=True)
    return p


def render_views(out_dir, coll_name="Scene", ortho=2.6, center_z=0.95):
    sc = bpy.context.scene
    old_cam, old_path = sc.camera, sc.render.filepath
    views = {
        "front": ((4.0, 0, center_z), (90, 0, 90)),
        "side": ((0, -4.0, center_z), (90, 0, 0)),
        "top": ((0.0, 0, 5.0), (0, 0, 90)),
    }
    out = []
    for nm, (loc, rot) in views.items():
        cd = bpy.data.cameras.new("View_" + nm)
        cd.type = "ORTHO"
        cd.ortho_scale = ortho
        cam = bpy.data.objects.new("View_" + nm, cd)
        bpy.data.collections[coll_name].objects.link(cam)
        cam.location = loc
        cam.rotation_euler = tuple(math.radians(a) for a in rot)
        sc.camera = cam
        p = os.path.join(out_dir, f"WDH1_view_{nm}.png")
        sc.render.filepath = p
        try:
            bpy.ops.render.render(write_still=True)
            out.append(p)
        except Exception as e:
            print(f"[WDH-1] 视图 {nm} 渲染失败: {e}")
    sc.camera, sc.render.filepath = old_cam, old_path
    return out
