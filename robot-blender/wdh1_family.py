"""
WDH-1 产品家族构型（R41–R47，方案见 iterations/R41_R48.md）。

由 build_robot.py 按 VARIANT 调用。所有函数的参数 B 为 build_robot 的命名空间，
沿用 Part / MAT / joint / helper / iface / actuator / screws / cable 等工具与尺寸常量。
坐标：底盘坐标系（base 空物体）= 世界坐标（base 在原点）。
"""
import math
from types import SimpleNamespace

from mathutils import Vector

# ---------------------------------------------------------------------------
# R41 差速底盘
# ---------------------------------------------------------------------------
DIFF_TRACK_IN = 0.075     # 驱动轮中心距底盘侧边（向内）
CASTER_R = 0.035
CASTER_X = 0.23           # 万向轮中心 |x|
CASTER_Y = 0.09           # 万向轮安装偏置（避开底盘控制器 / 风扇）


def ns(g):
    return g if isinstance(g, SimpleNamespace) else SimpleNamespace(**g)


def _hub_motor(B, name, wheel, spec):
    """轮毂电机轮（轮子坐标系，轴 Y）：轮胎、胎纹、轮毂、定子、绕组、轮轴、轮毂盖。"""
    WR, WW = B.WHEEL_R, B.WHEEL_W
    B.Part(name + "_tire", B.MAT["rubber"], wheel, coll="Structure") \
        .torus(WR - 0.018, 0.02, axis="Y", seg=48, seg2=16).done(smooth=True)
    tread = B.Part(name + "_tread", B.MAT["rubber"], wheel, coll="Structure")
    for tx, tz, a in B.radial(30, WR - 0.001):
        tread.box((0.008, WW * 0.7, 0.004), loc=(tx, 0, tz), rot=(0, -a + 90, 0))
    tread.done()
    B.Part(name + "_hub", B.MAT["alu"], wheel, coll="Structure") \
        .ring(WR * 0.55, WR - 0.03, WW * 0.9, axis="Y", seg=48).done(bevel=0.002)
    B.Part(name + "_hub_stator", B.MAT["steel_dark"], wheel, coll="Actuators") \
        .ring(0.012, WR * 0.5, WW * 0.6, axis="Y", seg=40).done(spec=spec)
    hw = B.Part(name + "_hub_windings", B.MAT["copper"], wheel, coll="Actuators")
    for hx, hz, a in B.radial(18, WR * 0.42):
        hw.box((0.008, WW * 0.62, 0.012), loc=(hx, 0, hz), rot=(0, -a, 0))
    hw.done()
    B.Part(name + "_hub_cap", B.MAT["alu_dark"], wheel, coll="Structure") \
        .cyl(WR * 0.3, 0.006, loc=(0, WW / 2, 0), axis="Y", seg=32) \
        .cyl(WR * 0.3, 0.006, loc=(0, -WW / 2, 0), axis="Y", seg=32).done()


def diff_base(B, b):
    WR, WW = B.WHEEL_R, B.WHEEL_W
    W = B.BASE_W
    zt = B.DECK_TOP
    yw = W / 2 - DIFF_TRACK_IN
    for side, s in (("L", 1), ("R", -1)):
        name = f"diff_{side}"
        m = B.helper(name, b, (0, s * yw, WR))
        # 门架支架：内侧竖板（轮内侧 → z 0.20）→ 水平板越过轮顶 → 外侧立柱接上层侧梁
        yi = -s * (WW / 2 + 0.012)                 # 内侧板中心（模组坐标）
        yo = s * (W / 2 - 0.02 - yw)               # 上层侧梁中心
        zb = 0.200 - WR                            # 水平板底面（模组坐标）
        br = B.Part(name + "_bracket", B.MAT["alu"], m, coll="Structure")
        br.box((0.05, 0.01, zb + 0.02), loc=(0, yi, (zb - 0.02) / 2))
        br.box((0.05, abs(yo - yi) + 0.01, 0.006), loc=(0, (yi + yo) / 2, zb + 0.003))
        # 外侧立柱顶到上层侧梁底面（zt − 0.02）
        br.box((0.05, 0.02, zt - 0.02 - (zb + WR + 0.006)),
               loc=(0, yo, (zb + 0.006 + zt - 0.02 - WR) / 2))
        B.iface(br.done(bevel=0.002, spec="差速驱动轮门架 6061"), name + "_wheel")
        wheel = B.joint(name + "_wheel", m, (0, 0, 0), size=0.04)
        _hub_motor(B, name, wheel, "差速轮毂电机 48 V / 400 W")
        B.iface(B.Part(name + "_axle", B.MAT["steel"], wheel, coll="Structure")
                .cyl(0.01, WW + 0.034, axis="Y", seg=16).done(), name + "_wheel")
        # 编码器 + 制动器（内侧）
        B.Part(name + "_wheel_brake", B.MAT["steel_dark"], m, coll="Actuators") \
            .ring(0.012, 0.024, 0.0025, loc=(0, yi + s * 0.00675, 0), axis="Y", seg=40) \
            .done(spec="24 V 电磁失电制动器 4 Nm")
        B.Part(name + "_wheel_enc_head", B.MAT["chip"], m, coll="Sensors") \
            .box((0.008, 0.0015, 0.006), loc=(0, yi + s * 0.00625, 0.017)).done(
                spec="磁编码器读头 17 位")
        B.cable(name + "_motor_cable", m, [(0, yi, 0.03), (0.02, yi, zb - 0.01),
                                          (0.03, (yi + yo) / 2, zb - 0.01)], 0.004)
    # 万向脚轮（前后）
    for fr, sx in (("front", 1), ("rear", -1)):
        name = f"caster_{fr}"
        cx = sx * CASTER_X
        mount = B.helper(name, b, (cx, CASTER_Y, 0))
        zs = 0.10
        B.Part(name + "_post", B.MAT["alu"], mount, coll="Structure") \
            .box((0.03, 0.03, zt - 0.008 - (zs + 0.012)),
                 loc=(0, 0, (zs + 0.012 + zt - 0.008) / 2)) \
            .box((0.06, 0.06, 0.006), loc=(0, 0, zt - 0.011)).done(bevel=0.001)
        B.iface(B.Part(name + "_plate", B.MAT["steel"], mount, coll="Structure")
                .cyl(0.028, 0.006, loc=(0, 0, zs + 0.003), seg=32)
                .cyl(0.028, 0.006, loc=(0, 0, zs + 0.009), seg=32).done(
                    spec="万向轮座 重载 + 推力轴承"), name + "_swivel")
        sw = B.joint(name + "_swivel", mount, (0, 0, zs), size=0.03)
        # 叉：顶盘（z 0~0.006，转座下方）+ 两侧板从 z=0 下探到轮轴（拖距 25 mm）
        hz = zs - CASTER_R + 0.006                  # 侧板高度（到轮轴下 6 mm）
        B.iface(B.Part(name + "_fork", B.MAT["steel_dark"], sw, coll="Structure")
                .cyl(0.026, 0.006, loc=(0, 0, -0.003), seg=32)
                .box((0.03, 0.004, hz), loc=(-0.0125, 0.017, -hz / 2))
                .box((0.03, 0.004, hz), loc=(-0.0125, -0.017, -hz / 2))
                .done(bevel=0.0008, spec="万向轮叉 冲压 Q235"), [name + "_swivel",
                                                               name + "_wheel"])
        wh = B.joint(name + "_wheel", sw, (-0.025, 0, CASTER_R - zs), size=0.02)
        B.Part(name + "_tire", B.MAT["rubber"], wh, coll="Structure") \
            .cyl(CASTER_R, 0.026, axis="Y", seg=32).done(bevel=0.004,
                                                          spec="PU 万向轮 φ70")
        B.iface(B.Part(name + "_axle", B.MAT["steel"], wh, coll="Structure")
                .cyl(0.005, 0.038, axis="Y", seg=12).done(), name + "_wheel")


# ---------------------------------------------------------------------------
# R42 麦克纳姆底盘
# ---------------------------------------------------------------------------
def mecanum_module(B, name, parent, x, y, hand):
    """hand=+1 / −1：辊子倾角方向（X 形布置）。"""
    WR, WW = B.WHEEL_R, B.WHEEL_W
    mz = 0.2
    m = B.helper(name, parent, (x, y, mz))
    hz = B.DECK_TOP - mz
    wz = WR - mz
    fk = B.Part(name + "_fork", B.MAT["alu"], m, coll="Structure")
    fk.box((0.09, 0.12, 0.008), loc=(0, 0, hz - 0.004))
    for s in (-1, 1):
        fk.box((0.05, 0.01, hz - wz + 0.02), loc=(0, s * (WW / 2 + 0.012),
                                                  (hz + wz - 0.02) / 2))
    B.iface(fk.done(bevel=0.002, spec="麦轮固定叉架 6061"), name + "_wheel")
    wheel = B.joint(name + "_wheel", m, (0, 0, wz), size=0.04)
    B.Part(name + "_hub", B.MAT["alu_dark"], wheel, coll="Structure") \
        .cyl(WR * 0.62, WW * 0.9, axis="Y", seg=40).done(bevel=0.002)
    B.Part(name + "_side_plates", B.MAT["alu"], wheel, coll="Structure") \
        .cyl(WR * 0.8, 0.004, loc=(0, WW / 2 - 0.002, 0), axis="Y", seg=40) \
        .cyl(WR * 0.8, 0.004, loc=(0, -WW / 2 + 0.002, 0), axis="Y", seg=40).done()
    rol = B.Part(name + "_rollers", B.MAT["rubber"], wheel, coll="Structure")
    k = math.sqrt(0.5)
    for rx, rz, a in B.radial(10, WR - 0.013):
        # 辊子轴线 = cos45°·轮轴(Y) + sin45°·切向（绕该点径向倾斜 45°，hand 决定旋向）
        ar = math.radians(a)
        tang = Vector((-math.sin(ar), 0.0, math.cos(ar)))
        d = Vector((0.0, 1.0, 0.0)) * k + tang * (k * hand)
        e = Vector((0, 0, 1)).rotation_difference(d).to_euler("XYZ")
        rol.cyl(0.011, WW * 1.05, loc=(rx, 0, rz),
                rot=tuple(math.degrees(x) for x in e), axis="Z", seg=14)
    rol.done(smooth=True, qty=10, spec="麦轮辊子 PU 邵A90（45° 布置）")
    B.Part(name + "_hub_stator", B.MAT["steel_dark"], wheel, coll="Actuators") \
        .ring(0.012, WR * 0.5, WW * 0.6, axis="Y", seg=40).done(
            spec="麦轮轮毂电机 48 V / 300 W")
    B.iface(B.Part(name + "_axle", B.MAT["steel"], wheel, coll="Structure")
            .cyl(0.01, WW + 0.05, axis="Y", seg=16).done(), name + "_wheel")
    B.cable(name + "_motor_cable", m, [(0, WW / 2 + 0.012, wz + 0.02),
                                       (0.02, 0.04, hz - 0.03), (-0.05, 0.02, hz - 0.02)],
            0.004)


def mecanum_base(B, b):
    L, W = B.BASE_L, B.BASE_W
    for nm, sx, sy, hand in (("FL", 1, 1, 1), ("FR", 1, -1, -1), ("RL", -1, 1, -1),
                             ("RR", -1, -1, 1)):
        mecanum_module(B, "mecanum_" + nm, b, sx * (L / 2 - 0.11), sy * (W / 2 - 0.1), hand)


# ---------------------------------------------------------------------------
# R43 折叠腿
# ---------------------------------------------------------------------------
SHANK = THIGH = 0.26
LEG_MODEL = "WJ-130"
LEG_KEY = "leg"
LEG_PY_IN, LEG_PY_OUT = 0.11, -0.125     # 内侧板 / 外侧板中心 y（连杆坐标）
LEG_T = 0.012


def _leg_link(B, name, jobj, jname_lo, jname_hi, length, R, L):
    """一根腿连杆：下端 +Y 内侧板接本关节输出盘，上端 −Y 外侧板 + 隔套托住上一关节后盖。
    输出盘面 y = −0.04 + L/2 → 内侧板在其外；模组壳体 y −0.04 ± L/2。"""
    y_out = -0.04 + L / 2
    y_back = -0.04 - L / 2
    p = B.Part(name, B.MAT["alu"], jobj, coll="Structure")
    # 下端输出转接盘 + 内侧板（z 0 → 0.45L+0.01）。内侧板短于半长：
    # 深蹲时本连杆内侧板（距上关节 ≥ 0.55L−0.01）与上一连杆内侧板（距该关节 ≤ 0.45L+0.01）
    # 径向不重叠，同一 y 平面也不会相碰
    zi = length * 0.45 + 0.01
    p.cyl(R * 0.72, LEG_PY_IN - LEG_T / 2 - y_out,
          loc=(0, (y_out + LEG_PY_IN - LEG_T / 2) / 2, 0), axis="Y", seg=40)
    p.box((0.07, LEG_T, zi), loc=(0, LEG_PY_IN, zi / 2))
    # 中段横梁（连接内外两板，z 0.45L）
    p.box((0.06, LEG_PY_IN - LEG_PY_OUT + LEG_T, 0.02),
          loc=(0, (LEG_PY_IN + LEG_PY_OUT) / 2, length * 0.45))
    # 上端外侧板（z 0.45L−0.01 → L+0.035，包住上一关节）+ 隔套到上一模组后盖
    zo0, zo1 = length * 0.45 - 0.01, length + 0.035
    p.box((0.07, LEG_T, zo1 - zo0), loc=(0, LEG_PY_OUT, (zo0 + zo1) / 2))
    p.cyl(R * 0.5, abs(y_back - (LEG_PY_OUT + LEG_T / 2)),
          loc=(0, (y_back + LEG_PY_OUT + LEG_T / 2) / 2, length), axis="Y", seg=32)
    ob = p.done(bevel=0.002, spec="腿部连杆 7075-T6 CNC 双侧板")
    B.iface(ob, [jname_lo, jname_hi])
    # 碳纤维外罩（两板之间）
    # 外罩（两板之间，避开两端关节模组 R+13 mm）
    zc0, zc1 = R + 0.013, length - R - 0.013
    B.Part(name + "_cover", B.MAT["shell"], jobj, coll="Shell") \
        .rbox((0.085, LEG_PY_IN - LEG_PY_OUT - LEG_T - 0.004, zc1 - zc0), 0.02,
              loc=(0, (LEG_PY_IN + LEG_PY_OUT) / 2, (zc0 + zc1) / 2)).done(
            smooth=True, spec="腿部外罩 PC/ABS")


def fold_legs(B, base_obj):
    """踝（固定在底盘）→ 小腿 → 膝 → 大腿 → 髋 → 腰部安装面。返回腰部安装父物体。"""
    R, L = B.ACT_MODELS[LEG_MODEL][:2]
    zt = B.DECK_TOP
    ax = B.helper("leg_base", base_obj, (B.COL_X, 0, zt + 0.008))
    # 踝座：底盘上的 U 型支座，托住踝模组（轴 Y）
    za = R + 0.02
    seat = B.Part("leg_ankle_seat", B.MAT["alu_dark"], ax, coll="Structure")
    seat.box((0.2, 0.3, 0.012), loc=(0, -0.01, 0.006))
    seat.box((0.08, 0.012, za + 0.03), loc=(0, -0.04 - L / 2 - 0.006, (za + 0.03) / 2))
    seat.box((0.08, 0.012, za + 0.03), loc=(0, LEG_PY_IN + LEG_T, (za + 0.03) / 2))
    B.iface(seat.done(bevel=0.002, spec="踝座 6061 CNC"), "leg_ankle")
    B.actuator("leg_ankle_act", ax, LEG_MODEL, loc=(0, -0.04, za), axis="Y",
               drives="leg_ankle")
    q = B.POSE.get("leg", [0.0, 0.0, 0.0])
    ja = B.joint("leg_ankle", ax, (0, 0, za), (0, q[0], 0), 0.08, key=LEG_KEY, axis="Y",
                 index=0)
    _leg_link(B, "leg_shank", ja, "leg_ankle", "leg_knee", SHANK, R, L)
    B.actuator("leg_knee_act", ja, LEG_MODEL, loc=(0, -0.04, SHANK), axis="Y",
               drives="leg_knee")
    jk = B.joint("leg_knee", ja, (0, 0, SHANK), (0, q[1], 0), 0.08, key=LEG_KEY, axis="Y",
                 index=1)
    _leg_link(B, "leg_thigh", jk, "leg_knee", "leg_hip", THIGH, R, L)
    B.actuator("leg_hip_act", jk, LEG_MODEL, loc=(0, -0.04, THIGH), axis="Y",
               drives="leg_hip")
    jh = B.joint("leg_hip", jk, (0, 0, THIGH), (0, q[2], 0), 0.08, key=LEG_KEY, axis="Y",
                 index=2)
    # 髋输出 → 腰部安装板（腰偏航模组坐在上面）
    hp = B.Part("leg_hip_plate", B.MAT["alu"], jh, coll="Structure")
    hp.cyl(R * 0.72, LEG_PY_IN - LEG_T / 2 - (-0.04 + L / 2),
           loc=(0, (-0.04 + L / 2 + LEG_PY_IN - LEG_T / 2) / 2, 0), axis="Y", seg=40)
    hp.box((0.07, LEG_T, R + 0.03), loc=(0, LEG_PY_IN, (R + 0.03) / 2))
    hp.box((0.16, 0.26, 0.012), loc=(0, 0, R + 0.036))
    B.iface(hp.done(bevel=0.002, spec="髋部输出板 7075-T6"), "leg_hip")
    top = B.helper("leg_top", jh, (0, 0, R + 0.042))
    # 线束分段随连杆走（每段挂在所在连杆上，跨关节处在中空轴内）
    B.cable("leg_cable_shank", ja, [(0.0, 0.0, 0.0), (0.03, (LEG_PY_IN + LEG_PY_OUT) / 2,
                                                     SHANK * 0.5), (0.0, 0.0, SHANK)], 0.005)
    B.cable("leg_cable_thigh", jk, [(0.0, 0.0, 0.0), (0.03, (LEG_PY_IN + LEG_PY_OUT) / 2,
                                                     THIGH * 0.5), (0.0, 0.0, THIGH)], 0.005)
    # 返回的父物体须让腰部零件与升降版保持同一局部坐标：torso() 以 MAST_TOP_OFF+0.006 为腰座
    return B.helper("leg_mount", top, (0, 0, -(B.MAST_TOP_OFF + 0.006)))


# ---------------------------------------------------------------------------
# R44 固定立柱
# ---------------------------------------------------------------------------
FIXED_H = 0.32


def fixed_column(B, base_obj):
    c = B.helper("fixed_column", base_obj, (B.COL_X, 0, B.COL_Z0))
    fr = B.Part("fixed_column_frame", B.MAT["alu"], c, coll="Structure")
    for sx in (-1, 1):
        for sy in (-1, 1):
            fr.box((0.02, 0.02, FIXED_H), loc=(sx * 0.055, sy * 0.07, FIXED_H / 2))
    fr.box((0.2, 0.22, 0.012), loc=(0, 0, 0.006))
    fr.done(bevel=0.002, spec="固定立柱 铝型材 20×20")
    B.Part("fixed_column_cover", B.MAT["shell"], c, coll="Shell") \
        .rtube((B.COVER_W, B.COVER_D, FIXED_H - 0.012), 0.02, 0.004,
               loc=(0, 0, (FIXED_H + 0.012) / 2)).done(spec="立柱外罩 PC/ABS")
    top = B.helper("fixed_column_top", c, (0, 0, FIXED_H))
    B.Part("fixed_column_top_plate", B.MAT["alu_dark"], top, coll="Structure") \
        .rbox((B.COVER_W + 0.014, B.COVER_D + 0.014, 0.012), 0.024,
              loc=(0, 0, 0.006)).done(bevel=0.002)
    B.cable("fixed_column_cable", c, [(0.03, 0, 0.0), (0.03, 0.02, FIXED_H * 0.5),
                                      (0.03, 0, FIXED_H - 0.01)], 0.006)
    return B.helper("fixed_mount", top, (0, 0, 0.012 - B.MAST_TOP_OFF - 0.006))


# ---------------------------------------------------------------------------
# R45 平行夹爪
# ---------------------------------------------------------------------------
GRIP_STROKE = 0.04


def gripper(B, name, parent, s, j7name):
    tf = B.Part(name + "_tool_flange", B.MAT["alu_dark"], parent, coll="Structure") \
        .cyl(0.025, 0.01, loc=(0, 0, -0.005), seg=40).done(
            bevel=0.001, spec="ISO 9409-1-50-4-M6 快换法兰")
    B.iface(tf, j7name)
    B.screws(name + "_tool_screws", parent,
             [(x * 0.8, y * 0.8, -0.01) for x, y, _ in B.radial(4, 0.025, 45)], "-Z", 0.004)
    h = B.helper(name, parent, (0, 0, -0.01))
    B.Part(name + "_body", B.MAT["alu"], h, coll="Structure") \
        .rbox((0.05, 0.1, 0.06), 0.008, loc=(0, 0, -0.03)).done(
            spec="电动平行夹爪 行程 0–80 mm / 夹持力 140 N")
    B.Part(name + "_body_cover", B.MAT["shell"], h, coll="Shell") \
        .rbox((0.054, 0.104, 0.04), 0.01, loc=(0, 0, -0.022)).done()
    B.Part(name + "_rail", B.MAT["steel"], h, coll="Actuators") \
        .box((0.012, 0.11, 0.006), loc=(0, 0, -0.063)).done(spec="微型导轨 MGN7")
    B.Part(name + "_led", B.MAT["led_blue"], h, coll="Sensors") \
        .ring(0.0342, 0.0352, 0.003, loc=(0, 0, -0.004), seg=48).done(spec="RGB 状态灯环")
    q = B.POSE.get("grip", 0.02)
    out = []
    for tag, sg in (("a", 1), ("b", -1)):
        jn = f"{name}_grip_{tag}"
        j = B.joint(jn, h, (0, sg * (0.012 + q), -0.066), size=0.02,
                    key="grip" if tag == "a" else None, axis="Y", kind="loc")
        j["wdh_zero"] = sg * 0.012
        f = B.Part(f"{name}_finger_{tag}", B.MAT["alu_dark"], j, coll="Structure")
        f.box((0.02, 0.012, 0.012), loc=(0, 0, 0.003))
        f.box((0.018, 0.008, 0.06), loc=(0, sg * 0.002, -0.03))
        B.iface(f.done(bevel=0.001, spec="夹爪指 7075 可换指尖"), jn)
        B.Part(f"{name}_pad_{tag}", B.MAT["rubber"], j, coll="Sensors") \
            .box((0.016, 0.002, 0.04), loc=(0, -sg * 0.003, -0.04)).done(
                spec="防滑指垫 TPU")
        out.append(j)
    # b 指跟随 a 指：loc_b = −loc_a（驱动器）
    ja, jb = out
    fc = jb.driver_add("location", 1)
    fc.driver.type = "SCRIPTED"
    v = fc.driver.variables.new()
    v.name, v.type = "a", "TRANSFORMS"
    v.targets[0].id = ja
    v.targets[0].transform_type = "LOC_Y"
    v.targets[0].transform_space = "LOCAL_SPACE"
    fc.driver.expression = "-a"
    return h


# ---------------------------------------------------------------------------
# 构型分发（build_robot 调用）
# ---------------------------------------------------------------------------
def build_base_drive(B, b):
    kind = B.VARIANT["base"]
    if kind == "diff":
        diff_base(B, b)
    elif kind == "mecanum":
        mecanum_base(B, b)
    else:
        return False
    return True


def build_torso_mount(B, b):
    """返回腰部安装父物体（替代升降滑台 car）；None 表示用默认升降柱。"""
    kind = B.VARIANT["torso"]
    if kind == "fold":
        return fold_legs(B, b)
    if kind == "fixed":
        return fixed_column(B, b)
    return None


# 各构型新增关节规格（追加到 wdh1_eng.JOINT_RULES）
JOINT_RULES = [
    (r"^diff_[LR]_wheel$", "continuous", "Y", None, None, 40, 20.0),
    (r"^caster_\w+_swivel$", "continuous", "Z", None, None, 0, 20.0),
    (r"^caster_\w+_wheel$", "continuous", "Y", None, None, 0, 40.0),
    (r"^mecanum_\w+_wheel$", "continuous", "Y", None, None, 30, 25.0),
    (r"^leg_ankle$", "revolute", "Y", -5, 72, 150, 2.0),
    (r"^leg_knee$", "revolute", "Y", -145, 5, 300, 2.0),
    (r"^leg_hip$", "revolute", "Y", -5, 72, 150, 2.0),
    # 夹爪：a 指 y = 0.012 + d（d ∈ −0.009~0.028），b 指由驱动器跟随 y = −(0.012 + d)
    (r"^arm_[LR]_hand_grip_a$", "prismatic", "Y", -0.009, 0.028, 140, 0.1),
    (r"^arm_[LR]_hand_grip_b$", "prismatic", "Y", -0.028, 0.009, 140, 0.1),
]

# 折叠腿检查姿态
FOLD_POSES = {
    "半蹲": {"leg": [35, -70, 35]},
    "深蹲": {"leg": [65, -130, 65]},
    "深蹲弯腰": {"leg": [65, -130, 65], "waist_pitch": 45},
}
