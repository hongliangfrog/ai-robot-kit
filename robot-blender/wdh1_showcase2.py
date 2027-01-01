"""
WDH-1 展示模块二（R31–R37，方案见 iterations/R31_R39.md）。
约定与 wdh1_showcase 相同：fn(g, out_dir) → 路径或路径列表；临时物体渲染后删除。
"""
import math
import os
import random
from types import SimpleNamespace

import bpy
from mathutils import Vector

import wdh1_eng as eng
import wdh1_visual as visual
import wdh1_showcase as sc1
from wdh1_showcase import (Temp, MatSwap, HideSet, WorldSwap, PoseSaver, TMP_COLL,
                           emat, cmat, text, new_cam, legend, robot_objects, tr,
                           contact_sheet, _target, _low_res, cam_half)

ENV = visual.ENV


def _env(ob):
    ob["wdh_studio"] = True
    return ob


def _m(B, key, col, metal=0.0, rough=0.5, emit=0.0):
    return visual._mat(B, key, col, metal, rough, emit)


# ===========================================================================
# R31 场景预设：lab / retail / hospital
# ===========================================================================
def _floor(B, key, col, rough=0.35):
    _env(B.Part("env_floor", _m(B, key, col, 0.0, rough), None, coll=ENV)
         .box((20, 20, 0.02), loc=(0, 0, -0.01)).done())


def _walls(B, col=(0.78, 0.8, 0.82)):
    w = B.Part("env_walls", _m(B, "env_wall", col, 0.0, 0.8), None, coll=ENV)
    w.box((0.2, 12.0, 4.0), loc=(-3.2, 0, 2.0))
    w.box((12.0, 0.2, 4.0), loc=(0, 3.6, 2.0))
    _env(w.done())


def _table(B, name, loc, size=(1.4, 0.7, 0.9), top="env_bench_top"):
    x, y, z0 = loc
    L, W, H = size
    tp = B.Part(name + "_top", _m(B, top, (0.85, 0.86, 0.88), 0.0, 0.3), None, coll=ENV)
    tp.box((L, W, 0.03), loc=(x, y, H - 0.015))
    _env(tp.done(bevel=0.003))
    lg = B.Part(name + "_legs", _m(B, "env_steel", (0.6, 0.6, 0.62), 1.0, 0.3), None,
                coll=ENV)
    for sx in (-1, 1):
        for sy in (-1, 1):
            lg.box((0.04, 0.04, H - 0.03), loc=(x + sx * (L / 2 - 0.05),
                                                 y + sy * (W / 2 - 0.05), (H - 0.03) / 2))
    _env(lg.done())


def _cobot(B, loc):
    """桌面 6 轴协作臂（简化连杆，摆一个工作姿态）。"""
    x, y, z = loc
    wm = _m(B, "env_cobot", (0.92, 0.93, 0.95), 0.0, 0.35)
    bm = _m(B, "env_cobot_joint", (0.15, 0.4, 0.8), 0.3, 0.35)
    p = B.Part("env_cobot_links", wm, None, coll=ENV)
    j = B.Part("env_cobot_joints", bm, None, coll=ENV)
    j.cyl(0.07, 0.1, loc=(x, y, z + 0.05), seg=32)
    p.cyl(0.05, 0.3, loc=(x, y, z + 0.25), seg=24)
    j.cyl(0.06, 0.12, loc=(x, y, z + 0.42), axis="Y", seg=32)
    p.cyl(0.045, 0.32, loc=(x + 0.13, y, z + 0.52), rot=(0, 55, 0), seg=24)
    j.cyl(0.05, 0.1, loc=(x + 0.26, y, z + 0.62), axis="Y", seg=32)
    p.cyl(0.035, 0.26, loc=(x + 0.36, y, z + 0.52), rot=(0, 120, 0), seg=24)
    j.cyl(0.04, 0.08, loc=(x + 0.46, y, z + 0.42), seg=24)
    p.cyl(0.025, 0.08, loc=(x + 0.46, y, z + 0.34), seg=16)
    _env(p.done(smooth=True))
    _env(j.done(smooth=True))


def lab(B):
    rng = random.Random(11)
    _floor(B, "env_lab_floor", (0.42, 0.44, 0.46))
    _walls(B)
    _table(B, "env_bench_a", (1.2, -0.9, 0))
    _table(B, "env_bench_b", (-1.6, 1.6, 0), (1.8, 0.8, 0.9))
    _cobot(B, (1.0, -0.9, 0.9))
    mon = B.Part("env_monitor", _m(B, "env_black", (0.02, 0.02, 0.02), 0.0, 0.4), None,
                 coll=ENV)
    mon.box((0.03, 0.55, 0.33), loc=(-1.75, 1.6, 1.25)).box((0.15, 0.2, 0.02),
                                                            loc=(-1.75, 1.6, 0.91))
    mon.box((0.02, 0.03, 0.3), loc=(-1.75, 1.6, 1.05))
    _env(mon.done(bevel=0.003))
    _env(B.Part("env_monitor_screen", _m(B, "env_screen_on", (0.1, 0.35, 0.8), 0, 0.2, 2.0),
                None, coll=ENV).box((0.002, 0.52, 0.3), loc=(-1.733, 1.6, 1.25)).done())
    bx = B.Part("env_parts_bins", _m(B, "env_bin", (0.9, 0.3, 0.1), 0.0, 0.5), None, coll=ENV)
    for i in range(6):
        bx.box((0.16, 0.1, 0.07), loc=(1.5 + (i % 3) * 0.17 - 0.17, -1.12 + (i // 3) * 0.11,
                                       0.935 + rng.uniform(0, 0.002)))
    _env(bx.done(bevel=0.004))


def retail(B):
    rng = random.Random(5)
    _floor(B, "env_retail_floor", (0.7, 0.68, 0.64), 0.25)
    _walls(B, (0.93, 0.92, 0.9))
    cols = [(0.85, 0.15, 0.2), (0.1, 0.5, 0.85), (0.95, 0.75, 0.1), (0.2, 0.7, 0.35),
            (0.95, 0.95, 0.95), (0.6, 0.2, 0.7)]
    for gi, (gx, gy) in enumerate(((1.3, -1.2), (1.3, 0.6), (-1.8, 2.4))):
        fr = B.Part(f"env_gondola_{gi}", _m(B, "env_gondola", (0.9, 0.9, 0.9), 0.2, 0.4),
                    None, coll=ENV)
        fr.box((0.5, 1.2, 0.05), loc=(gx, gy, 0.05))
        fr.box((0.05, 1.2, 1.6), loc=(gx - 0.22, gy, 0.8))
        for z in (0.45, 0.85, 1.25):
            fr.box((0.45, 1.2, 0.02), loc=(gx, gy, z))
        _env(fr.done())
        for z in (0.46, 0.86, 1.26):
            y = gy - 0.56
            while y < gy + 0.55:
                w = rng.uniform(0.06, 0.12)
                k = rng.randrange(len(cols))
                h = rng.uniform(0.12, 0.28)
                _env(B.Part(f"env_goods_{gi}_{z}_{y:.2f}",
                            _m(B, f"env_goods_{k}", cols[k], 0.0, 0.45), None, coll=ENV)
                     .box((0.2, w, h), loc=(gx + 0.05, y + w / 2, z + 0.01 + h / 2))
                     .done(bevel=0.002))
                y += w + 0.012
    ck = B.Part("env_checkout", _m(B, "env_counter", (0.25, 0.25, 0.28), 0.1, 0.4), None,
                coll=ENV)
    ck.box((0.6, 1.4, 0.95), loc=(-1.9, -1.2, 0.475))
    _env(ck.done(bevel=0.01))
    ar = B.Part("env_floor_arrows", _m(B, "env_line", (0.95, 0.75, 0.05), 0, 0.5), None,
                coll=ENV)
    for i in range(4):
        ar.box((0.25, 0.06, 0.002), loc=(0.2 + i * 0.5, -0.75, 0.001))
        ar.cone(0.08, 0.0, 0.14, loc=(0.4 + i * 0.5, -0.75, 0.001), axis="X", seg=3,
                scale=(1, 1, 0.01))
    _env(ar.done())


def hospital(B):
    _floor(B, "env_hosp_floor", (0.72, 0.84, 0.84), 0.3)
    _walls(B, (0.94, 0.96, 0.96))
    bed = B.Part("env_bed_frame", _m(B, "env_steel", (0.6, 0.6, 0.62), 1.0, 0.3), None,
                 coll=ENV)
    bx, by = 0.3, 1.6
    bed.box((2.0, 0.95, 0.06), loc=(bx, by, 0.55))
    for sx in (-1, 1):
        for sy in (-1, 1):
            bed.box((0.04, 0.04, 0.55), loc=(bx + sx * 0.95, by + sy * 0.43, 0.275))
    bed.box((0.04, 0.95, 0.5), loc=(bx - 1.0, by, 0.8))
    _env(bed.done())
    _env(B.Part("env_bed_mattress", _m(B, "env_linen", (0.95, 0.97, 0.98), 0, 0.8), None,
                coll=ENV).box((1.95, 0.9, 0.14), loc=(bx, by, 0.65)).done(bevel=0.03))
    _env(B.Part("env_bed_blanket", _m(B, "env_blanket", (0.45, 0.72, 0.8), 0, 0.85), None,
                coll=ENV).box((1.2, 0.94, 0.05), loc=(bx + 0.35, by, 0.73)).done(bevel=0.02))
    _env(B.Part("env_bedside", _m(B, "env_cab", (0.9, 0.9, 0.88), 0, 0.5), None, coll=ENV)
         .box((0.45, 0.45, 0.75), loc=(bx - 0.8, by - 0.8, 0.375)).done(bevel=0.01))
    iv = B.Part("env_iv_pole", B.MAT["env_steel"], None, coll=ENV)
    iv.cyl(0.012, 1.9, loc=(bx - 1.25, by + 0.6, 0.95), seg=16)
    iv.cyl(0.25, 0.02, loc=(bx - 1.25, by + 0.6, 0.02), seg=5)
    iv.box((0.3, 0.012, 0.012), loc=(bx - 1.25, by + 0.6, 1.88))
    _env(iv.done())
    _env(B.Part("env_iv_bag", _m(B, "env_iv", (0.85, 0.92, 1.0), 0, 0.1), None, coll=ENV)
         .box((0.1, 0.03, 0.18), loc=(bx - 1.12, by + 0.6, 1.72)).done(bevel=0.01))
    cart = B.Part("env_med_cart", _m(B, "env_cart", (0.3, 0.55, 0.85), 0.1, 0.4), None,
                  coll=ENV)
    cart.box((0.6, 0.45, 0.8), loc=(1.4, -1.3, 0.48))
    for i in range(4):
        cart.box((0.58, 0.005, 0.15), loc=(1.4, -1.53, 0.2 + i * 0.18))
    _env(cart.done(bevel=0.01))


LOOKS = {"lab": lab, "retail": retail, "hospital": hospital}


def apply_look(g, look):
    fn = LOOKS.get(look)
    if fn is None:
        return False
    B = SimpleNamespace(**g)
    fl = bpy.data.objects.get("floor")
    if fl:
        fl.hide_render = fl.hide_viewport = True
    bd = bpy.data.objects.get("env_studio_backdrop")
    if bd:
        bpy.data.objects.remove(bd, do_unlink=True)
    fn(B)
    print(f"[WDH-1] 场景: {look}")
    return True


# ===========================================================================
# R32 热力伪彩图
# ===========================================================================
HEAT = (  # (匹配片段, 发热等级)
    ("compute_module", 1.0), ("compute_soc", 1.0), ("compute_fins", 0.85),
    ("dcdc", 0.8), ("_windings", 0.75), ("_driver_chips", 0.7), ("_driver_pcb", 0.6),
    ("_stator", 0.6), ("lift_motor", 0.6), ("_steer_motor", 0.55), ("_hub_windings", 0.6),
    ("_hub_stator", 0.5), ("main_contactor", 0.5), ("precharge_resistor", 0.65),
    ("battery_cells", 0.35), ("battery_bms", 0.45), ("pdu", 0.45), ("head_compute", 0.7),
    ("_brake", 0.3), ("_linear_actuators", 0.45), ("safety_plc", 0.35),
    ("chassis_controller", 0.45), ("arm_driver", 0.55),
)
RAMP = ((0.0, (0.02, 0.03, 0.2)), (0.3, (0.0, 0.55, 0.9)), (0.55, (0.95, 0.85, 0.1)),
        (0.8, (1.0, 0.25, 0.05)), (1.0, (1.0, 0.95, 0.9)))
ACT_HEAT = {"WJ-130": 1.0, "WJ-100": 0.85, "WJ-80": 0.7, "WJ-60": 0.55, "WJ-50": 0.45}


def _ramp(t):
    for (a, ca), (b, cb) in zip(RAMP, RAMP[1:]):
        if t <= b:
            k = (t - a) / (b - a)
            return tuple(ca[i] + (cb[i] - ca[i]) * k for i in range(3))
    return RAMP[-1][1]


def _heat_of(ob):
    n = ob.name
    for frag, h in HEAT:
        if frag in n:
            if ob.get("wdh_act"):
                h *= ACT_HEAT.get(str(ob["wdh_act"]), 0.6)
            return h
    return 0.05


def render_thermal(g, out_dir):
    B = SimpleNamespace(**g)
    tmp, sw, hs = Temp(), MatSwap(), HideSet()
    lv = {}
    for ob in robot_objects():
        cn = ob.users_collection[0].name
        if cn in ("Labels",):
            hs.hide(ob)
            continue
        h = _heat_of(ob)
        if cn == "Shell":
            h = 0.02
        q = round(h * 10) / 10
        if q not in lv:
            lv[q] = B.MAT[emat(B, f"sc_heat_{q:.1f}", _ramp(q), 0.4 + 5.0 * q)]
        sw.set(ob, lv[q])
        if cn == "Shell":
            hs.hide(ob)      # 外壳隐藏，露出内部热源
    for ob in bpy.data.objects:
        if ob.type == "LIGHT" or (ob.users_collection and
                                  ob.users_collection[0].name == ENV):
            hs.hide(ob)
    ws = WorldSwap((0.003, 0.003, 0.006))
    t = _target()
    cam = new_cam(tmp, "sc_heat_cam", t + Vector((3.3, -2.9, 0.7)), t, 35)
    legend(tmp, B, cam, [(tr("Low", "低"), _ramp(0.0)), (tr("", ""), _ramp(0.3)),
                         (tr("Medium", "中"), _ramp(0.55)), (tr("", ""), _ramp(0.8)),
                         (tr("High", "高"), _ramp(1.0)),
                         (tr("Relative heat estimate, not a CFD result",
                             "相对发热估算示意，非热仿真结果"), None)],
           tr("Thermal map (illustrative)", "热分布示意"))
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_thermal.png"))
    ws.restore()
    sw.restore()
    hs.restore()
    tmp.clear()
    return p


# ===========================================================================
# R33 装配序列
# ===========================================================================
STEPS = (  # 标题, 判定(物体名, 子系统) → 本步新装
    (("Chassis frame", "底盘框架"),
     lambda n, s: s == "CHS" and not n.startswith(("base_shell", "base_parting", "base_side",
                                                    "base_top_seal", "base_light", "bumper",
                                                    "lidar", "front_logo"))),
    (("Swerve modules", "舵轮模组"), lambda n, s: s == "WHL"),
    (("Battery + electrics", "电池 + 电气"),
     lambda n, s: s in ("BAT", "HRN") or n.startswith(("safety_", "precharge", "pdu",
                                                       "dcdc", "main_contactor"))),
    (("Lift column", "升降立柱"), lambda n, s: s == "LFT"),
    (("Waist + torso", "腰部 + 躯干"),
     lambda n, s: s == "TRS" or (s == "ACT" and n.startswith(("waist",)))),
    (("Arms, head, shells", "双臂 / 头部 / 外壳"), lambda n, s: True),
)


def render_assembly(g, out_dir):
    B = SimpleNamespace(**g)
    obs = robot_objects()
    step_of = {}
    for ob in obs:
        s = sc1._sub_of(ob)
        n = ob.name
        for i, (_, fn) in enumerate(STEPS):
            if fn(n, s):
                step_of[n] = i
                break
    hi = B.MAT[emat(B, "sc_asm_new", (1.0, 0.45, 0.08), 1.5)]
    rr = _low_res()
    wk = emat(B, "sc_legend_txt", (0.95, 0.95, 0.95), 3.0)
    out = []
    for k, ((en, zh), _) in enumerate(STEPS):
        tmp, sw, hs = Temp(), MatSwap(), HideSet()
        for ob in obs:
            st = step_of.get(ob.name, len(STEPS) - 1)
            if st > k:
                hs.hide(ob)
            elif st == k:
                sw.set(ob, hi)
        t = _target()
        cam = new_cam(tmp, f"sc_asm_cam{k}", t + Vector((3.2, -2.7, 0.6)),
                      t + Vector((0, 0, -0.1)), 40, True, 5.6)
        hw, hh = cam_half(cam, 1.0)
        text(tmp, B, f"sc_asm_t{k}", f"{k + 1} / {len(STEPS)}  {tr(en, zh)}", hh * 0.07, wk,
             cam, (-hw * 0.9, -hh * 0.85, -1.0), "LEFT")
        p = visual._render_still(cam, os.path.join(out_dir, f"WDH1_assembly_{k + 1}.png"))
        out += [p] if p else []
        sw.restore()
        hs.restore()
        tmp.clear()
    rr()
    sheet = contact_sheet(out, os.path.join(out_dir, "WDH1_assembly.png"), cols=3)
    return out + ([sheet] if sheet else [])


# ===========================================================================
# R34 超微距
# ===========================================================================
MACROS = (  # 名称, 目标物体, 相机偏移（目标局部方向由世界轴给出）, 镜头
    ("harmonic", "arm_R_J4_teeth", (0.05, -0.12, 0.06), 100),
    ("tactile", "arm_L_hand_finger1_tactile_fpc", (0.03, -0.06, 0.02), 100),
    ("slewing", "swerve_FR_slew_teeth", (0.09, -0.12, 0.05), 100),
)


def render_macro(g, out_dir):
    out = []
    hs = HideSet()
    # 微距要看内部：外壳隐藏
    for ob in robot_objects():
        if ob.users_collection[0].name == "Shell":
            hs.hide(ob)
    for nm, tgt, off, lens in MACROS:
        ob = bpy.data.objects.get(tgt)
        if ob is None:
            continue
        tmp = Temp()
        a, b = sc1.wbox(ob)
        c = (a + b) / 2
        cam = new_cam(tmp, f"sc_macro_{nm}", c + Vector(off), c, lens, True, 2.0)
        cam.data.clip_start = 0.002
        p = visual._render_still(cam, os.path.join(out_dir, f"WDH1_macro_{nm}.png"))
        out += [p] if p else []
        tmp.clear()
    hs.restore()
    return out


# ===========================================================================
# R36 R4 基线 vs 当前 对比
# ===========================================================================
def render_compare(g, out_dir):
    tmp, hs = Temp(), HideSet()
    cam = sc1._hero_cam(tmp)
    rr = _low_res()
    cur = visual._render_still(cam, os.path.join(out_dir, "WDH1_compare_now.png"))
    for ob in robot_objects():
        if ob.get("wdh_r5"):
            hs.hide(ob)
    base = visual._render_still(cam, os.path.join(out_dir, "WDH1_compare_r4.png"))
    hs.restore()
    rr()
    tmp.clear()
    sheet = contact_sheet([base, cur], os.path.join(out_dir, "WDH1_compare.png"), cols=2)
    return [p for p in (base, cur, sheet) if p]


# ===========================================================================
# R37 表情屏动画
# ===========================================================================
FACES = {  # 表情: [(y, z)]，表情屏坐标 y ±0.03，z −0.054~−0.036（头部坐标）
    "smile": [(-0.024 + i * 0.006, -0.049 + 0.006 * ((-0.024 + i * 0.006) / 0.024) ** 2)
              for i in range(9)],
    "blink": [(-0.024 + i * 0.006, -0.045) for i in range(9)],
    "focus": [(y, -0.045) for y in (-0.02, -0.014, 0.014, 0.02)] +
             [(y, -0.041) for y in (-0.017, 0.017)],
    "wow": [(0.006 * math.cos(a), -0.045 + 0.006 * math.sin(a))
            for a in [i * math.pi / 4 for i in range(8)]],
}


def build_faces(g):
    """生成 4 组表情点阵（头部子物体），默认只显示 smile；返回 {表情: 物体}。"""
    B = SimpleNamespace(**g)
    hd = bpy.data.objects.get("head")
    if hd is None or not bpy.data.objects.get("face_oled"):
        return {}
    old = bpy.data.objects.get("face_smile")
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    out = {}
    for nm, pts in FACES.items():
        p = B.Part(f"face_expr_{nm}", B.MAT["led_white"], hd, coll="Labels")
        for y, z in pts:
            p.cyl(0.0014, 0.0004, loc=(0.0692, y, z), axis="X", seg=10)
        ob = p.done()
        ob["wdh_bom_skip"] = True
        ob.hide_render = ob.hide_viewport = nm != "smile"
        out[nm] = ob
    return out


def key_face(faces, frame, which):
    for nm, ob in faces.items():
        ob.hide_render = ob.hide_viewport = nm != which
        ob.keyframe_insert("hide_render", frame=frame)
        ob.keyframe_insert("hide_viewport", frame=frame)


def clear_face_anim(faces):
    for nm, ob in faces.items():
        ob.animation_data_clear()
        ob.hide_render = ob.hide_viewport = nm != "smile"


# ===========================================================================
# 注册
# ===========================================================================
EXTRA_TASKS = (
    ("--thermal", render_thermal, "R32 热分布示意"),
    ("--assembly", render_assembly, "R33 装配序列"),
    ("--macro", render_macro, "R34 超微距"),
    ("--compare", render_compare, "R36 R4 vs 当前"),
    ("--lineup", lambda g, d: render_lineup(g, d), "R49 家族合影"),
)


# ===========================================================================
# R49 家族合影：读取各变体已生成的 .blend，把机器人集合追加进当前场景并排排列
# ===========================================================================
LINEUP_COLLS = ("Shell", "Structure", "Actuators", "Electronics", "Sensors", "Cables",
                "Labels")


def render_lineup(g, out_dir):
    import wdh1_variants as V
    root_dir = os.path.dirname(os.path.abspath(__file__))
    tmp = Temp()
    added_colls, x = [], 0.0
    spacing = 1.25
    names = [n for n in V.VARIANTS if n != V.DEFAULT]
    for i, name in enumerate(names):
        p = os.path.join(root_dir, "variants", name, "WDH1_wheeled_humanoid.blend")
        if not os.path.exists(p):
            continue
        with bpy.data.libraries.load(p, link=False) as (src, dst):
            dst.collections = [c for c in src.collections if c in LINEUP_COLLS]
        grp = bpy.data.collections.new(f"sc_lineup_{name}")
        for c in dst.collections:
            if c is not None:
                grp.children.link(c)
                added_colls.append(c)
        inst = bpy.data.objects.new(f"sc_lineup_inst_{name}", None)
        inst.instance_type, inst.instance_collection = "COLLECTION", grp
        k = i + 1
        inst.location = ((k // 2) * -0.35, (1 if k % 2 else -1) * spacing * ((k + 1) // 2), 0)
        bpy.data.collections[TMP_COLL].objects.link(inst)
        tmp.add(inst)
        added_colls.append(grp)
        x += 1
    if not x:
        print("[WDH-1] 家族合影：没有已构建的变体（先运行 tools/build_family.sh）")
        return None
    t = _target()
    cam = new_cam(tmp, "sc_lineup_cam", t + Vector((5.8, -0.6, 0.35)), t + Vector((-0.3, 0, -0.1)),
                  26, True, 8.0)
    B = SimpleNamespace(**g)
    wk = emat(B, "sc_legend_txt", (0.95, 0.95, 0.95), 3.0)
    hw, hh = cam_half(cam, 1.0)
    text(tmp, B, "sc_lineup_title", tr("WDH-1 product family", "WDH-1 产品家族"), hh * 0.07,
         wk, cam, (0, hh * 0.82, -1.0))
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_lineup.png"))
    tmp.clear()
    for c in reversed(added_colls):
        for o in list(c.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(c)
    return p
_ = (eng, PoseSaver)
