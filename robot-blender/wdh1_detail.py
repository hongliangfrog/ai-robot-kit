"""
WDH-1 R5 组件细化模块（对应 components/*.md）。

由 build_robot.py 在整机搭建完成后调用：
    detail.run(globals(), selected)
selected 为组件编号集合（如 {"P0-3", "P0-4"}）或 {"all"}。

每个组件是一个用 @component 注册的函数，参数 B 为建模脚本的命名空间
（Part / MAT / iface / helper / cable / screws / 各尺寸常量）。
零件一律挂在已有的连杆 / 辅助空物体下，按名称查找，不改整机尺寸体系。
"""
import re
from types import SimpleNamespace

import bpy

REGISTRY = {}   # 编号 -> (标题, 函数, post)，post=True 的组件在其余组件之后执行


def component(cid, title, post=False):
    """post=True：需要看到其它组件产物的收尾组件（线束接插件、垫圈）。"""
    def deco(fn):
        REGISTRY[cid] = (title, fn, post)
        return fn
    return deco


def enabled(sel, cid):
    """建模阶段（整机搭建时）判断某组件是否启用，如 P0-1 需要改手指层级。"""
    return "all" in sel or cid in sel or cid.split("-")[0] in sel


class MissingPart(KeyError):
    """变体中不存在的部件（R48）：组件整体或部分跳过。"""


def obj(name):
    ob = bpy.data.objects.get(name)
    if ob is None:
        raise MissingPart(name)
    return ob


def has(*names):
    return all(bpy.data.objects.get(n) is not None for n in names)


def selected_ids(sel):
    """sel: {"all"} / {"P0"} / {"P0-3", "P1-2"} → 按注册顺序的编号列表。"""
    if not sel:
        return []
    ids = [cid for cid in REGISTRY if enabled(sel, cid)]
    return ([c for c in ids if not REGISTRY[c][2]] +
            [c for c in ids if REGISTRY[c][2]])


def run(g, sel):
    B = SimpleNamespace(**g)
    done = []
    for cid in selected_ids(sel):
        title, fn, _ = REGISTRY[cid]
        bpy.context.view_layer.update()     # 刷新 matrix_world（P0-2 需要）
        before = set(bpy.data.objects.keys())
        try:
            fn(B)
        except MissingPart as e:       # R48：变体没有该部件（如差速版无舵轮）
            print(f"[WDH-1] R5 {cid} {title}: 变体无此部件（{e}），部分跳过")
        new = [o for o in bpy.data.objects if o.name not in before]
        for o in new:
            o["wdh_r5"] = cid          # 供 r5_audit 定位
        n = len(new)
        print(f"[WDH-1] R5 {cid} {title}: +{n} 物体")
        done.append(cid)
    return done


# ---------------------------------------------------------------------------
# P0-3 舵轮转向轴系
# 坐标（舵轮模组坐标系 m，原点 = 转向轴与安装面交点）：
#   回转支承 z 0.010–0.030（内径 R35），吊装支架顶板 z 0.030–0.038
#   转向电机 x 0.06，R28(z<0.055) / R32，因此锁紧螺母外接圆取 R27
# 轮子坐标系（wheel，轴 Y）：轮毂盖外侧 |y| = 0.033，叉臂内侧 |y| = 0.037
# ---------------------------------------------------------------------------
SHAFT_R = 0.020          # φ40 转向主轴
BRG_RI, BRG_RO = 0.020, 0.034   # 7008 角接触球轴承 40×68（按模组比例缩短宽度）


def _swerve_steering(B, name):
    m = obj(name)
    steer = obj(name + "_steer")
    wheel = obj(name + "_wheel")
    sj = name + "_steer"
    wj = name + "_wheel"

    # 转向主轴：从叉架顶板上表面穿过回转支承、吊装支架顶板，上端出 12 mm
    z_bot, z_top = 0.006, 0.050
    B.iface(B.Part(name + "_steer_shaft", B.MAT["steel"], steer, coll="Actuators")
            .cyl(SHAFT_R, z_top - z_bot, loc=(0, 0, (z_bot + z_top) / 2), seg=32)
            .done(spec="转向主轴 φ40 40Cr 调质"), sj)
    # 成对角接触球轴承（背对背），外圈装在回转支承内孔（固定侧）
    brg = B.Part(name + "_steer_bearings", B.MAT["steel"], m, coll="Actuators")
    for zc in (0.0145, 0.0255):
        brg.ring(BRG_RI, BRG_RO, 0.009, loc=(0, 0, zc), seg=40)
    B.iface(brg.done(qty=2, spec="7008 AC 角接触球轴承 背对背 DB"), sj)
    # 锁紧螺母（压在吊装支架顶板上）+ 平键
    B.iface(B.Part(name + "_steer_locknut", B.MAT["steel_dark"], steer,
                   coll="Actuators")
            .ring(SHAFT_R, 0.027, 0.008, loc=(0, 0, 0.042), seg=6)
            .done(spec="KM8 锁紧螺母 M40×1.5 + MB8 止动垫圈"), sj)
    B.iface(B.Part(name + "_steer_key", B.MAT["steel"], steer, coll="Actuators")
            .box((0.006, 0.006, 0.02), loc=(SHAFT_R - 0.002, 0, 0.018))
            .done(spec="GB/T 1096 平键 6×6×20"), sj)

    # 轮毂电机编码器：码盘随轮转（+Y 侧），读头装在叉臂内侧，轴向间隙 0.5 mm
    B.Part(name + "_wheel_enc_disc", B.MAT["magnet"], wheel, coll="Sensors") \
        .ring(0.012, 0.022, 0.001, loc=(0, 0.034, 0), axis="Y", seg=40) \
        .done(spec="磁码盘 多极 64 对极")
    whl_z = wheel.location.z
    B.Part(name + "_wheel_enc_head", B.MAT["chip"], steer, coll="Sensors") \
        .box((0.008, 0.0015, 0.006), loc=(0, 0.03625, whl_z + 0.017)) \
        .done(spec="磁编码器读头 17 位 (轮速)")
    # 电磁制动器：衔铁盘随轮转（−Y 侧），定子装叉臂内侧，气隙 0.2 mm
    B.Part(name + "_wheel_brake_armature", B.MAT["steel"], wheel, coll="Actuators") \
        .ring(0.012, 0.024, 0.001, loc=(0, -0.0338, 0), axis="Y", seg=40) \
        .done(spec="制动器衔铁盘")
    B.Part(name + "_wheel_brake", B.MAT["steel_dark"], steer, coll="Actuators") \
        .ring(0.012, 0.024, 0.0025, loc=(0, -0.03575, whl_z), axis="Y", seg=40) \
        .done(spec="24 V 电磁失电制动器 2 Nm")
    B.Part(name + "_wheel_brake_coil", B.MAT["copper"], steer, coll="Actuators") \
        .ring(0.015, 0.021, 0.0018, loc=(0, -0.0361, whl_z), axis="Y", seg=32) \
        .done()
    _ = wj


@component("P0-3", "舵轮转向轴系")
def p0_3_swerve(B):
    if not has("swerve_FL"):          # 差速 / 麦轮变体无转向轴系
        return
    for nm in ("FL", "FR", "RL", "RR"):
        _swerve_steering(B, "swerve_" + nm)


# ---------------------------------------------------------------------------
# P0-4 升降安全件
# 立柱坐标系 c（原点 = 立柱底法兰下表面）：
#   滑台 z 行程 0.11–0.36，滑台本体 x −0.05~−0.02，y ±0.075，z ±0.05
#   背板 x −0.076~−0.064，导轨 |y| 0.0475–0.0625，滑块 x −0.056~−0.044，|y| ≤ 0.069
# ---------------------------------------------------------------------------
@component("P0-4", "升降安全件")
def p0_4_lift_safety(B):
    if not has("lift_column"):
        return
    c = obj("lift_column")
    lo = B.LIFT_ZERO - 0.09 - 0.05       # 滑台最低位下沿 0.060
    hi = B.LIFT_ZERO + 0.16 + 0.05       # 滑台最高位上沿 0.410
    gap = 0.003
    bx, by, br = -0.035, 0.068, 0.006    # 缓冲柱位置（滑台底面投影内，避开导轨与滑块）
    bh = 0.012

    # 硬限位：背板伸出 4 个支架 + 聚氨酯缓冲柱，行程两端各留 3 mm
    brk = B.Part("lift_stop_brackets", B.MAT["steel_dark"], c, coll="Structure")
    pad = B.Part("lift_stop_buffers", B.MAT["rubber"], c, coll="Structure")
    for sy in (-1, 1):
        # 下限位：缓冲柱顶面 = lo − gap，支架在缓冲柱下方
        zt = lo - gap
        pad.cyl(br, bh, loc=(bx, sy * by, zt - bh / 2), seg=20)
        brk.box((0.035, 0.01, 0.006), loc=(-0.0465, sy * by, zt - bh - 0.003))
        # 上限位：缓冲柱底面 = hi + gap，支架在缓冲柱上方
        zb = hi + gap
        pad.cyl(br, bh, loc=(bx, sy * by, zb + bh / 2), seg=20)
        brk.box((0.035, 0.01, 0.006), loc=(-0.0465, sy * by, zb + bh + 0.003))
    brk.done(bevel=0.0008, qty=4, spec="限位支架 Q235 镀锌 6 mm")
    pad.done(qty=4, spec="聚氨酯缓冲柱 φ12×12 邵A90")
    B.screws("lift_stop_screws", c,
             [(-0.076, sy * by, z) for sy in (-1, 1)       # 从背板后侧拧入
              for z in (lo - gap - bh - 0.003, hi + gap + bh + 0.003)],
             "-X", 0.003)

    # 上下限位开关：M8 接近开关对准滑台 −Y 侧面（间隙 3 mm），装在 L 型支架上
    sy_face = -0.075 - gap
    sw = B.Part("lift_limit_switches", B.MAT["steel"], c, coll="Sensors")
    sb = B.Part("lift_limit_switch_brackets", B.MAT["alu_dark"], c, coll="Structure")
    for z in (lo + 0.015, hi - 0.015):
        sw.cyl(0.004, 0.012, loc=(bx, sy_face - 0.006, z), axis="Y", seg=16)
        sb.box((0.039, 0.010, 0.016), loc=(-0.0505, -0.085, z))   # 贴背板侧边，避开外罩圆角
    sw.done(qty=2, spec="M8 电感式接近开关 PNP NO Sn 2 mm")
    sb.done(bevel=0.0005, qty=2, spec="开关支架 6061 L 型")
    B.cable("lift_limit_cable", c,
            [(bx, -0.087, lo + 0.015), (-0.06, -0.085, 0.2),
             (bx, -0.087, hi - 0.015)], 0.0015)

    # 升降电机失电抱闸段 + 编码器后盖（电机倒置，本体 z −0.09 ~ −0.01）
    # 抱闸为环形，套在电机后轴伸（R12）外，贴电机本体底面
    B.Part("lift_motor_brake", B.MAT["steel_dark"], c, coll="Actuators") \
        .ring(0.012, 0.0225, 0.02, loc=(-0.035, 0, -0.10), seg=40).done(
            spec="24 V 失电抱闸 4 Nm（断电不下坠）")
    B.Part("lift_motor_encoder_cap", B.MAT["alu_dark"], c, coll="Actuators") \
        .cyl(0.02, 0.015, loc=(-0.035, 0, -0.1175), seg=32).done(
            bevel=0.001, spec="绝对值编码器 23 位 后盖")


def parse_args(args):
    """--detail all | P0 | P0-3,P0-4 ；--no-detail 关闭。默认 all。"""
    if "--no-detail" in args:
        return set()
    if "--detail" in args:
        i = args.index("--detail")
        if i + 1 < len(args):
            return {s.strip() for s in re.split(r"[,\s]+", args[i + 1]) if s.strip()}
    return {"all"}


# ===========================================================================
# 通用几何工具
# ===========================================================================
import math  # noqa: E402
from mathutils import Vector  # noqa: E402

_UV = {"X": ((0, 1, 0), (0, 0, 1)), "Y": ((0, 0, 1), (1, 0, 0)),
       "Z": ((1, 0, 0), (0, 1, 0))}
_AV = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}


def sector(p, ax, ri, ro, z0, z1, t0, t1, n=6):
    """在 Part p 中加一个环扇形块：绕局部轴 ax，半径 ri–ro，轴向 z0–z1，
    角度 t0–t1（度，右手定则，U×V=A）。关节正转 q 时角度 θ → θ+q。"""
    U, V, A = Vector(_UV[ax][0]), Vector(_UV[ax][1]), Vector(_AV[ax])
    z0, z1 = min(z0, z1), max(z0, z1)
    bm, rings = p.bm, []
    for i in range(n + 1):
        th = math.radians(t0 + (t1 - t0) * i / n)
        d = U * math.cos(th) + V * math.sin(th)
        rings.append([bm.verts.new(d * r + A * z)
                      for r, z in ((ri, z0), (ro, z0), (ro, z1), (ri, z1))])
    for i in range(n):
        a, b = rings[i], rings[i + 1]
        for k in range(4):
            k2 = (k + 1) % 4
            bm.faces.new((a[k], b[k], b[k2], a[k2]))
    bm.faces.new(rings[0])
    bm.faces.new(list(reversed(rings[-1])))
    return p


def _deg_rot(t):
    """把局部 +Z 转到方向 t 的欧拉角（度，XYZ）。"""
    e = Vector((0, 0, 1)).rotation_difference(Vector(t).normalized()).to_euler("XYZ")
    return tuple(math.degrees(a) for a in e)


def _group(ob, grp):
    ob["wdh_group"] = grp
    return ob


# ===========================================================================
# P0-1 灵巧手细化（指节圆角、拇指旋转关节在 build_robot.finger/hand 中完成）
# 手坐标系：手指沿 −Z，掌心朝 −s·Y；手指根部 z=−0.124，x = ±0.01 / ±0.03，宽 17 mm
# ===========================================================================
@component("P0-1", "灵巧手细化")
def p0_1_hand(B):
    if not has("arm_L_hand_palm_frame"):      # 夹爪变体无灵巧手
        return
    for side, s in (("L", 1), ("R", -1)):
        n = f"arm_{side}_hand"
        h = obj(n)
        # 指根耳板 ×5：位于手指之间 3 mm 间隙和两外侧，销轴两端插入
        ear = B.Part(n + "_finger_ears", B.MAT["alu"], h, coll="Structure")
        for x in (-0.0405, -0.02, 0.0, 0.02, 0.0405):
            ear.box((0.0025, 0.012, 0.012), loc=(x, 0, -0.123))   # 与掌架底板一体加工
        ear.done(qty=5, spec="指根耳板 7075-T6 2.5 mm")
        # 传动：丝杠螺母滑块 + 手掌导轨 + 腱绳（螺母 → 指根）
        nut = B.Part(n + "_drive_nuts", B.MAT["copper"], h, coll="Actuators")
        for x in (-0.03, -0.01, 0.01, 0.03):
            nut.box((0.007, 0.006, 0.008), loc=(x, -s * 0.004, -0.095))
        nut.done(qty=4, spec="微型丝杠螺母滑块 M3×0.5 POM")
        B.Part(n + "_drive_rail", B.MAT["steel"], h, coll="Actuators") \
            .box((0.07, 0.0015, 0.024), loc=(0, -s * 0.0078, -0.1)).done(
                spec="微型直线导轨 MGN5")
        for i, x in enumerate((-0.03, -0.01, 0.01, 0.03)):
            B.cable(f"{n}_tendon_cable_{i}", h,
                    [(x, -s * 0.004, -0.099), (x, -s * 0.006, -0.112),
                     (x, -s * 0.005, -0.122)], 0.0006, "steel")
        # 拇指旋转驱动：微型减速电机，位于拇指安装座后方（掌内）
        # 电机放在掌内掌心侧（直线驱动器与掌垫之间），经锥齿轮驱动拇指座
        B.Part(n + "_thumb_rot_motor", B.MAT["steel_dark"], h, coll="Actuators") \
            .cyl(0.003, 0.012, loc=(0.02, -s * 0.0133, -0.065), seg=16).done(
                spec="φ6 微型减速电机 1:136 + 磁编码器")
        # 指尖触觉：末节掌侧柔性 PCB + 3×4 触点
        for fn in [f"{n}_finger{i}" for i in range(4)] + [n + "_thumb"]:
            j2 = obj(fn + "_j2")
            w = 0.019 if fn.endswith("thumb") else 0.017
            ln = 0.022 if fn.endswith("thumb") or fn[-1] in "12" else 0.02
            yf = -s * (w * 0.4 + 0.0004)
            B.Part(fn + "_tactile_fpc", B.MAT["pcb"], j2, coll="Sensors") \
                .box((w * 0.75, 0.0006, ln * 0.55), loc=(0, yf, -ln * 0.5)).done(
                    spec="柔性触觉 FPC 3×4 电容阵列")
            dots = B.Part(fn + "_tactile_taxels", B.MAT["copper"], j2, coll="Sensors")
            for ix in range(3):
                for iz in range(4):
                    dots.box((0.0018, 0.0003, 0.0018),
                             loc=((ix - 1) * w * 0.22, yf - s * 0.00045,
                                  -ln * (0.3 + iz * 0.13)))
            dots.done(qty=12)["wdh_bom_skip"] = True     # 触点属于 FPC，不单列
        # 手背盖板（+s·Y 侧）+ 4 颗 M2
        B.Part(n + "_back_cover", B.MAT["shell"], h, coll="Shell") \
            .rbox((0.08, 0.09, 0.002), 0.008, loc=(0, s * 0.0195, -0.073),
                  rot=(90, 0, 0)).done(spec="手背盖板 PC/ABS 可拆")
        B.screws(n + "_back_cover_screws", h,
                 [(x, s * 0.0205, z) for x in (-0.034, 0.034) for z in (-0.034, -0.112)],
                 "Y" if s > 0 else "-Y", 0.002)


# ===========================================================================
# P0-2 关节机械限位（硬限位 = 软限位 ±3°）
# 挡块（随子连杆）与限位块（固定侧）位于模组壳体外 R+1.5 ~ R+5.5 mm，
# 轴向在输出端面内侧 0.02L–0.10L（避开散热筋、U 型夹、输出转接盘）
# ===========================================================================
HARD_MARGIN = 3.0    # 度
DOG_W = 6.0          # 挡块角宽
PAD_W = 1.2          # 缓冲垫角宽
STOP_DOG_DIR = {     # 关节 → 挡块在子连杆中的角度（度，见 sector 角度定义）
    "waist_yaw": 90, "neck_yaw": 90,        # +Y
    "waist_pitch": 0, "neck_pitch": 0,      # 上
    "J1": 135,                              # 前下 45°
    "J2": -90, "J4": 180, "J6": 180,        # 下（U 型夹底板方向）
    "J3": 0, "J5": 0, "J7": 0,
}


def _actuator_of(jname):
    for ob in bpy.data.objects:
        if ob.get("wdh_act_model") and str(ob.get("wdh_drives", "")) == jname:
            return ob
    return None


def _hard_stop(B, jname, dog_dir):
    j = obj(jname)
    rule = B.eng.joint_rule(jname)
    act = _actuator_of(jname)
    if rule is None or act is None:
        return
    _, _, ax, lo, hi, _, _ = rule
    R, L = B.ACT_MODELS[str(act["wdh_act_model"])][:2]
    # 模组在关节父坐标系中的位姿 → 输出端面的轴向坐标 + 指向模组本体的方向
    M = j.parent.matrix_world.inverted() @ act.matrix_world
    a = Vector(_AV[ax])
    jl = j.location.copy()
    p_face = M @ Vector((0, 0, L / 2))
    z_face = (p_face - jl).dot(a)
    dirb = -1.0 if (M.to_3x3() @ Vector((0, 0, 1))).dot(a) > 0 else 1.0
    za, zb = z_face + dirb * 0.02 * L, z_face + dirb * 0.10 * L
    ri, ro = R + 0.0015, R + 0.0055

    dog = B.Part(jname + "_stop_dog", B.MAT["steel_dark"], j, coll="Structure")
    sector(dog, ax, ri, ro, za, zb, dog_dir - DOG_W / 2, dog_dir + DOG_W / 2, 3)
    _stop(B, dog.done(spec="限位挡块 40Cr 淬火"), jname)

    fr = B.helper(jname + "_stop_frame", j.parent, tuple(jl))
    up = dog_dir + hi + HARD_MARGIN + DOG_W / 2          # 上限接触角
    dn = dog_dir + lo - HARD_MARGIN - DOG_W / 2 + 360    # 下限接触角
    blk = B.Part(jname + "_stop_block", B.MAT["steel_dark"], fr, coll="Structure")
    pad = B.Part(jname + "_stop_pads", B.MAT["rubber"], fr, coll="Structure")
    if dn - up < 40:                                    # 缺口小：合成一块
        sector(blk, ax, ri, ro, za, zb, up + PAD_W, dn - PAD_W, 4)
        sector(pad, ax, ri, ro, za, zb, up, up + PAD_W, 1)
        sector(pad, ax, ri, ro, za, zb, dn - PAD_W, dn, 1)
        nb = 1
    else:                                               # 缺口大：上下限各一块
        sector(blk, ax, ri, ro, za, zb, up + PAD_W, up + 10, 3)
        sector(blk, ax, ri, ro, za, zb, dn - 10, dn - PAD_W, 3)
        sector(pad, ax, ri, ro, za, zb, up, up + PAD_W, 1)
        sector(pad, ax, ri, ro, za, zb, dn - PAD_W, dn, 1)
        nb = 2
    _stop(B, blk.done(qty=nb, spec="限位块 40Cr（与模组壳体输出端连接）"), jname)
    _stop(B, pad.done(qty=2, spec="聚氨酯缓冲垫 邵A90"), jname)


def _stop(B, ob, jname):
    """挡块/限位块紧贴模组壳体，对关节两侧其余零件按设计接触面处理；
    挡块与限位块之间由 wdh_stop 标记强制检查（见 wdh1_eng._interference_hits）。"""
    B.iface(ob, jname)
    ob["wdh_stop"] = True
    return ob


@component("P0-2", "关节机械限位")
def p0_2_hard_stops(B):
    for jn in ("waist_yaw", "waist_pitch", "neck_yaw", "neck_pitch"):
        _hard_stop(B, jn, STOP_DOG_DIR[jn])
    for side in ("L", "R"):
        for jn in (f"arm_{side}_J1_shoulder_pitch", f"arm_{side}_J2_shoulder_roll",
                   f"arm_{side}_J3_upperarm_yaw", f"arm_{side}_J4_elbow",
                   f"arm_{side}_J5_forearm_yaw", f"arm_{side}_J6_wrist_pitch",
                   f"arm_{side}_J7_wrist_roll"):
            # J2 挡块朝下：左 −105°~30°、右 −210°~−75° 扫掠均避开朝内的 A 板（θ≈180° / 0°）
            _hard_stop(B, jn, STOP_DOG_DIR[jn.split("_")[2]])


# ===========================================================================
# P0-5 线束接插件（收尾：处理所有线缆曲线，含其它组件新增的线缆）
# ===========================================================================
def _conn_kind(r):
    if r >= 0.005:
        return "power", (0.022, 0.016, 0.02), "动力接插件 XT60 等效"
    if r >= 0.003:
        return "microfit", (0.014, 0.010, 0.014), "Molex Micro-Fit 3.0 等效"
    return "gh", (0.008, 0.005, 0.009), "JST GH 1.25 等效"


@component("P0-5", "线束接插件", post=True)
def p0_5_harness(B):
    cables = [ob for ob in bpy.data.objects
              if ob.type == "CURVE" and B.eng.in_coll(ob, "Cables")
              and "tendon" not in ob.name]
    for ob in cables:
        sp = ob.data.splines[0]
        pts = [bp.co.copy() for bp in sp.bezier_points] if sp.type == "BEZIER" \
            else [p.co.xyz.copy() for p in sp.points]
        if len(pts) < 2:
            continue
        r = ob.data.bevel_depth
        kind, (cw, cd, cl), spec = _conn_kind(r)
        base = "harness_" + B.eng.normalize(ob.name)
        conn = B.Part(base + "_conn", B.MAT["black"], ob.parent, coll="Cables")
        boot = B.Part(base + "_boot", B.MAT["rubber"], ob.parent, coll="Cables")
        for p, q in ((pts[0], pts[1]), (pts[-1], pts[-2])):
            t = (p - q)
            if t.length < 1e-6:
                continue
            t.normalize()
            rot = _deg_rot(t)
            conn.box((cw, cd, cl), loc=tuple(p - t * cl / 2), rot=rot)
            boot.cone(r * 1.9, r * 1.15, 4 * r, loc=tuple(p - t * (cl + 2 * r)),
                      rot=rot, seg=16)
        _group(conn.done(bevel=min(cw, cd) * 0.08, qty=2, spec=spec),
               f"harness_conn_{kind}")
        _group(boot.done(qty=2, spec="线缆护套 TPE（应力释放）"),
               f"harness_boot_{kind}")
        if len(pts) > 2:
            clip = B.Part(base + "_clips", B.MAT["black"], ob.parent, coll="Cables")
            for i in range(1, len(pts) - 1):
                t = pts[i + 1] - pts[i - 1]
                if t.length < 1e-6:
                    continue
                clip.torus(r + 0.0015, 0.0008, loc=tuple(pts[i]), rot=_deg_rot(t),
                           seg=20, seg2=6)
            _group(clip.done(qty=len(pts) - 2, spec="尼龙线夹 / 扎带座"),
                   "harness_clip")


# ===========================================================================
# P1-1 紧固件（平垫圈在 build_robot.screws 中统一加）
# ===========================================================================
@component("P1-1", "紧固件")
def p1_1_fasteners(B):
    if has("lift_column", "lift"):
        # 升降立柱底座 → 顶甲板 M5 ×4（避开外罩壁）
        B.screws("lift_base_screws", obj("lift_column"),
                 [(sx * 0.093, sy * 0.104, 0.012) for sx in (-1, 1) for sy in (-1, 1)],
                 "Z", 0.005)
        # 桅杆顶板 → 腰部安装 M4 ×4（R75 均布，在腰偏航模组外）
        B.screws("lift_top_plate_screws", obj("lift"),
                 [(x, y, B.MAST_TOP_OFF + 0.006) for x, y, _ in B.radial(4, 0.075, 45)],
                 "Z", 0.004)
    elif has("fixed_column"):
        B.screws("fixed_column_base_screws", obj("fixed_column"),
                 [(sx * 0.093, sy * 0.104, 0.012) for sx in (-1, 1) for sy in (-1, 1)],
                 "Z", 0.005)
    elif has("leg_base"):
        B.screws("leg_ankle_seat_screws", obj("leg_base"),
                 [(sx * 0.09, -0.01 + sy * 0.14, 0.012) for sx in (-1, 1) for sy in (-1, 1)],
                 "Z", 0.005)
    # 躯干底板 → 腰俯仰输出板 M4 ×4
    B.screws("torso_base_screws", obj("torso"),
             [(sx * 0.03, 0.04 + sy * 0.035, 0.012) for sx in (-1, 1) for sy in (-1, 1)],
             "Z", 0.004)
    # 舵轮 / 麦轮吊装支架 → 顶甲板 M4 ×4 ×4（从甲板上方拧入）
    b = obj("base")
    pre = "swerve_" if has("swerve_FL") else ("mecanum_" if has("mecanum_FL") else None)
    for nm in (("FL", "FR", "RL", "RR") if pre else ()):
        m = obj(pre + nm)
        x, y = m.location.x - 0.025, m.location.y
        B.screws(f"{pre}{nm}_hanger_screws", b,
                 [(x + dx, y + dy, B.DECK_TOP + 0.008)
                  for dx in (-0.025, 0.025) for dy in (-0.045, 0.045)], "Z", 0.004)
    # U 型夹输出侧板 → 输出转接盘 M3 ×4（J2 / J4 / J6，双臂）
    for y in B.YOKES:
        ai, o = "XY".index(y["along"]), y["osgn"]
        oax = (y["along"] if o > 0 else "-" + y["along"])
        pts = []
        for _, _, ang in B.radial(4, 1.0, 45):
            c, sn = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            p = [0.0, 0.0, 0.0]
            p[ai] = o * (y["gap"] / 2 + y["t"])
            p[1 - ai] = y["R"] * 0.5 * c
            p[2] = y["R"] * 0.5 * sn
            pts.append(tuple(p))
        ob = B.screws(y["name"] + "_adapter_screws", y["joint"], pts, oax, 0.003)
        B.iface(ob, y["jname"])
        w = bpy.data.objects.get(y["name"] + "_adapter_screws_washers")
        if w:
            B.iface(w, y["jname"])


# ===========================================================================
# P1-2 轴向固定件
# ===========================================================================
@component("P1-2", "轴向固定件")
def p1_2_axial(B):
    # U 型夹惰轮销轴：伸出段 + DIN 471 挡圈
    for y in B.YOKES:
        ai, o = "XY".index(y["along"]), y["osgn"]
        oax = (y["along"] if o > 0 else "-" + y["along"])
        R, e = y["R"], y["gap"] / 2 + y["t"]

        def v(a):
            p = [0.0, 0.0, 0.0]
            p[ai] = a
            return tuple(p)
        B.iface(B.Part(y["name"] + "_idler_pin_ext", B.MAT["steel"], y["pf"],
                       coll="Actuators")
                .cyl(R * 0.3, 0.003, loc=v(-o * (e + 0.0015)), axis=oax, seg=20)
                .done(), y["jname"])
        B.iface(B.Part(y["name"] + "_circlip", B.MAT["steel_dark"], y["pf"],
                       coll="Actuators")
                .ring(R * 0.28, R * 0.38, 0.001, loc=v(-o * (e + 0.0015)), axis=oax,
                      seg=24).done(spec=f"DIN 471 轴用挡圈 {R * 0.6 * 1000:.0f}"),
                y["jname"])
    # 升降丝杠上端：轴端 + 锁紧螺母（压在上轴承座顶面）
    if has("lift_column"):
        c = obj("lift_column")
        H = B.COL_H
        B.Part("lift_screw_stub", B.MAT["steel"], c, coll="Actuators") \
            .cyl(0.006, 0.027, loc=(-0.035, 0, H - 0.03 + 0.0135), seg=16).done()
        B.Part("lift_screw_locknut", B.MAT["steel_dark"], c, coll="Actuators") \
            .ring(0.006, 0.011, 0.006, loc=(-0.035, 0, H - 0.007), seg=6).done(
                spec="锁紧螺母 M12×1 GB/T 812")
    # 舵轮轮轴两端固定螺母（叉臂外侧）
    for nm in (("FL", "FR", "RL", "RR") if has("swerve_FL") else ()):
        n = "swerve_" + nm
        st, wh = obj(n + "_steer"), obj(n + "_wheel")
        nut = B.Part(n + "_axle_nuts", B.MAT["steel_dark"], st, coll="Structure")
        for sy in (-1, 1):
            nut.ring(0.009, 0.015, 0.006, loc=(0, sy * 0.05, wh.location.z),
                     axis="Y", seg=6)
        B.iface(nut.done(qty=2, spec="轮轴锁紧螺母 M20×1.5"), n + "_wheel")


# ===========================================================================
# P1-3 散热
# ===========================================================================
@component("P1-3", "散热")
def p1_3_thermal(B):
    # 关节模组：壳体中段 5 道周向散热筋，高 1.5 mm
    for root in [o for o in bpy.data.objects if o.get("wdh_act_model")]:
        model = str(root["wdh_act_model"])
        R, L = B.ACT_MODELS[model][:2]
        fin = B.Part(root.name[:-6] + "_cooling_fins", B.MAT["shell_metal"], root,
                     coll="Actuators")
        for k in (-2, -1, 0, 1, 2):
            fin.ring(R * 0.99, R + 0.0015, L * 0.03, loc=(0, 0, k * 0.15 * L), seg=48)
        ob = fin.done(qty=1, spec="壳体散热筋（压铸一体）")
        ob["wdh_group"] = f"{model}_cooling_fins"
        ob["wdh_act"] = model
        ob["wdh_bom_skip"] = True          # 与压铸壳体一体，不单列物料
        if root.get("wdh_drives"):
            B.iface(ob, str(root["wdh_drives"]))
    # 躯干风道：计算模组外罩（包住鳍片和风扇）+ 两条排风烟囱通向顶部通风槽
    t = obj("torso")
    B.Part("torso_air_duct", B.MAT["black"], t, coll="Structure") \
        .rtube((0.108, 0.168, 0.082), 0.012, 0.0015, loc=(0, 0, 0.204)) \
        .rbox((0.108, 0.168, 0.0015), 0.012, loc=(0, 0, 0.2448)).done(
            spec="风道罩 PC 阻燃 V-0")
    ch = B.Part("torso_exhaust_chimneys", B.MAT["black"], t, coll="Structure")
    for sy in (-1, 1):
        # 在顶部通风槽正下方，穿过隔板 / 肩梁开口；x 0.012 避开 5G 模组
        ch.rtube((0.03, 0.03, 0.2), 0.006, 0.0012, loc=(0.012, sy * 0.075, 0.3465))
    ch.done(qty=2, spec="排风烟囱 PC 阻燃 V-0")
    # 底盘：侧面格栅防尘网框
    b = obj("base")
    so_x, so_y = B.BASE_L / 2 + 0.021, B.BASE_W / 2 + 0.021
    flt = B.Part("base_dust_filters", B.MAT["black"], b, coll="Structure")
    for sy in (-1, 1):
        flt.box((0.13, 0.004, 0.08), loc=(-0.204, sy * (so_y - 0.008), B.BASE_Z0 + 0.17))
    flt.done(qty=2, spec="防尘滤网框 + 不锈钢网 60 目")
    # 排风扇下移到 z=0.115、y=±0.07（避开后舵轮扫掠圆、后防撞条、充电触点），
    # 后围板对应位置开排风格栅
    ez_old, ez_new = B.BASE_Z0 + 0.19, 0.115
    for i, sy in enumerate((1, -1)):
        for nm in (f"base_fan_{i}", f"base_fan_blades_{i}"):
            obj(nm).location = (0.0, -sy * 0.01, ez_new - ez_old)
    gr = B.Part("base_rear_exhaust_grille", B.MAT["chip"], b, coll="Shell")
    for sy in (-1, 1):
        for k in range(6):
            gr.box((0.0012, 0.005, 0.026),     # 顶 z 0.127 < 超声波下沿 0.129
                   loc=(-so_x - 0.0006, sy * (0.04 + k * 0.012), 0.114))
    gr.done(qty=12)


# ===========================================================================
# P1-4 安全电气（底盘内 |x| ≤ 0.155，电池上方 z≈0.21 的安装板上）
# ===========================================================================
@component("P1-4", "安全电气")
def p1_4_safety(B):
    b = obj("base")
    zp = 0.21
    B.Part("safety_din_plate", B.MAT["steel"], b, coll="Structure") \
        .box((0.13, 0.08, 0.0015), loc=(0, 0.16, zp)) \
        .box((0.13, 0.08, 0.0015), loc=(0, -0.16, zp)).done(
            qty=2, spec="安装板 1.5 mm 镀锌板")
    # 隔离柱：默认从底板立起（R5 已验证）；差速变体底板收窄且驱动轮在 |y|≥0.215 附近，
    # 改为从安装板角部（y=±0.19，PLC / 继电器 / 预充件在 |y|≤0.19 之内的 x 范围外）吊到顶甲板
    so = B.Part("safety_standoffs", B.MAT["alu"], b, coll="Structure")
    hang = getattr(B, "VARIANT", {}).get("base") == "diff"
    for x in (-0.055, 0.055):
        for y in (0.19, -0.19):
            if hang:
                z0, z1 = zp + 0.00075, B.DECK_TOP - 0.02      # 到上层框架底面
            else:
                z0, z1 = B.BASE_Z0, zp - 0.00075
            so.cyl(0.004, z1 - z0, loc=(x, y, (z0 + z1) / 2), seg=12)
    so.done(qty=8, spec="M4 铝隔离柱" + ("（吊装）" if hang else ""))
    B.Part("safety_din_rail", B.MAT["steel"], b, coll="Structure") \
        .box((0.13, 0.035, 0.0075), loc=(0, 0.16, zp + 0.0045)).done(
            spec="DIN 导轨 TS35")
    top = zp + 0.0083
    B.Part("safety_plc", B.MAT["alu_dark"], b, coll="Electronics") \
        .box((0.045, 0.06, 0.07), loc=(-0.0375, 0.16, top + 0.035)) \
        .box((0.03, 0.06, 0.07), loc=(0.0035, 0.16, top + 0.035)).done(
            bevel=0.002, qty=1, spec="安全 PLC 主模块 + IO 扩展 PL e / SIL 3")
    B.Part("safety_relays", B.MAT["yellow"], b, coll="Electronics") \
        .box((0.0125, 0.06, 0.07), loc=(0.0375, 0.16, top + 0.035)) \
        .box((0.0125, 0.06, 0.07), loc=(0.0525, 0.16, top + 0.035)).done(
            bevel=0.001, qty=2, spec="双通道安全继电器 24 VDC")
    B.Part("precharge_resistor", B.MAT["alu"], b, coll="Electronics") \
        .box((0.06, 0.03, 0.02), loc=(-0.02, -0.16, zp + 0.011)).done(
            bevel=0.002, spec="铝壳预充电阻 100 Ω / 100 W")
    B.Part("precharge_relay", B.MAT["black"], b, coll="Electronics") \
        .box((0.03, 0.03, 0.035), loc=(0.04, -0.16, zp + 0.01825)).done(
            bevel=0.002, spec="预充继电器 100 V / 10 A")
    # 急停回路：底盘急停、上身急停总线、安全触边、安全激光 → 安全 PLC
    L, W, zt = B.BASE_L, B.BASE_W, B.DECK_TOP
    for nm, pts in (
            ("estop", [(-L / 2 + 0.06, W / 2 - 0.06, zt - 0.01), (-0.15, 0.2, 0.28),
                       (-0.04, 0.16, top + 0.075)]),
            ("bumper_f", [(L / 2 + 0.005, 0.2, B.BASE_Z0 + 0.03), (0.2, 0.22, 0.2),
                          (0.0, 0.16, top + 0.075)]),
            ("bumper_r", [(-L / 2 - 0.005, 0.22, B.BASE_Z0 + 0.03),
                          (-0.2, 0.22, 0.2), (-0.05, 0.14, top + 0.075)]),
            ("lidar", [(L / 2 - 0.035, W / 2 - 0.035, zt - 0.01), (0.15, 0.2, 0.3),
                       (-0.02, 0.17, top + 0.075)])):
        B.cable(f"safety_loop_{nm}", b, pts, 0.002, "cable_yellow")


# ===========================================================================
# P1-5 电池细节
# ===========================================================================
@component("P1-5", "电池细节")
def p1_5_battery(B):
    bp = obj("battery_pack")
    nx, ny, r = 14, 13, 0.0092
    pitch = 2 * r * 1.03
    x0, y0 = -(nx - 1) * pitch / 2, -(ny - 1) * pitch / 2
    for lay, z in (("lower", -0.044), ("upper", 0.008)):
        h = B.Part(f"battery_holder_{lay}", B.MAT["black"], bp, coll="Structure") \
            .ring(r, pitch / 2, 0.008, loc=(x0, y0, z), seg=16) \
            .done(qty=nx * ny, spec="电芯支架杯 PC V-0（上下两层）")
        h["wdh_group"] = "battery_cell_holder"
        for nm, cnt, off in (("ArrayX", nx, (pitch, 0, 0)), ("ArrayY", ny, (0, pitch, 0))):
            a = h.modifiers.new(nm, "ARRAY")
            a.count, a.use_relative_offset = cnt, False
            a.use_constant_offset, a.constant_offset_displace = True, off
    B.Part("battery_thermal_pad", B.MAT["rubber"], bp, coll="Structure") \
        .box((nx * pitch, ny * pitch, 0.002), loc=(0, 0, -0.0525)).done(
            spec="导热硅胶垫 2 mm 3 W/m·K")
    for i in range(6):
        cx = x0 + (1 + i * 2.4) * pitch
        cy = y0 + (2 + (i % 3) * 4) * pitch
        B.cable(f"battery_ntc_{i}", bp, [(cx, cy, 0.017), (cx * 0.7, cy * 0.5, 0.026),
                                         (-0.08 + i * 0.03, 0.0, 0.034)],
                0.0006, "cable_black")
    B.Part("battery_vent_valve", B.MAT["black"], bp, coll="Structure") \
        .cyl(0.008, 0.012, loc=(-0.158, 0.08, 0.0), axis="-X", seg=20) \
        .cyl(0.011, 0.003, loc=(-0.1535, 0.08, 0.0), axis="-X", seg=6).done(
            spec="防爆透气阀 M12 IP67")


# ===========================================================================
# P1-6 外壳内部结构
# ===========================================================================
@component("P1-6", "外壳内部结构")
def p1_6_shell_internals(B):
    b = obj("base")
    L, W, zt = B.BASE_L, B.BASE_W, B.DECK_TOP
    so_x, so_y = L / 2 + 0.021, W / 2 + 0.021
    B.Part("base_shell_top_ribs", B.MAT["shell"], b, coll="Shell") \
        .rtube((2 * so_x - 0.02, 2 * so_y - 0.02, 0.005), 0.05, 0.002,
               loc=(0, 0, zt + 0.0115)).done(spec="顶盖加强筋（注塑一体）")
    boss = B.Part("base_shell_top_bosses", B.MAT["shell"], b, coll="Shell")
    pts = [(sx * (so_x - 0.03), sy * (so_y - 0.09)) for sx in (-1, 1) for sy in (-1, 1)] + \
          [(sx * 0.12, sy * (so_y - 0.02)) for sx in (-1, 1) for sy in (-1, 1)]
    for x, y in pts:
        boss.ring(0.0017, 0.0045, 0.005, loc=(x, y, zt + 0.0115), seg=16)
    boss.done(qty=len(pts), spec="螺柱 + M4 热熔铜螺母")
    snap = B.Part("base_skirt_snaps", B.MAT["shell"], b, coll="Shell")
    for sx in (-1, 1):
        for y in (-0.15, 0.15):
            snap.box((0.004, 0.02, 0.008), loc=(sx * (so_x - 0.006), y, zt + 0.004))
    for sy in (-1, 1):
        for x in (-0.2, 0.2):
            snap.box((0.02, 0.004, 0.008), loc=(x, sy * (so_y - 0.006), zt + 0.004))
    snap.done(qty=8, spec="围板卡扣（注塑一体）")
    t = obj("torso")
    bx = -B.TORSO_D / 2
    tb = B.Part("torso_cover_bosses", B.MAT["shell"], t, coll="Shell")
    for sy in (-1, 1):
        for sz in (-1, 1):
            # 壳面在 y=±40 处 x≈−97 mm，螺柱从 −97 向内 14 mm
            tb.ring(0.0012, 0.004, 0.014, loc=(bx + 0.0125, sy * 0.04, 0.3 + sz * 0.088),
                    axis="X", seg=16)
    tb.done(qty=4, spec="检修盖螺柱 + M3 热熔铜螺母")


# ===========================================================================
# P2-1 头部显示与相机模组
# ===========================================================================
@component("P2-1", "头部显示与相机模组")
def p2_1_head(B):
    hd = obj("head")
    B.Part("face_oled", B.MAT["oled"], hd, coll="Sensors") \
        .box((0.002, 0.07, 0.018), loc=(0.068, 0, -0.045)).done(   # 面罩内、深度相机下方
            spec="柔性 OLED 表情屏 70×18 mm")
    # 双目传感器板：贴相机横梁后面（x 0.075），避开侧梁
    sb = B.Part("stereo_sensor_boards", B.MAT["pcb"], hd, coll="Electronics")
    for y in (-0.035, 0.035):
        sb.box((0.002, 0.017, 0.017), loc=(0.074, y, 0.01))
    sb.done(qty=2, spec="图像传感器板 全局快门 1/2.9\" + M12 镜头座")
    # 相机支架：两根侧梁（y ±0.05，贴横梁侧后）→ 横梁（贴头部安装板前面 x −0.036）
    # 侧梁在计算板（|y| ≤ 0.04）外侧；横梁在风扇环（z 0.01–0.05）下方
    br = B.Part("stereo_cam_brackets", B.MAT["alu"], hd, coll="Structure")
    for sy in (-1, 1):
        br.box((0.111, 0.006, 0.008), loc=(0.0195, sy * 0.05, 0.006))
    br.box((0.006, 0.106, 0.012), loc=(-0.033, 0, 0.002))
    br.done(bevel=0.0008, qty=1, spec="相机支架 6061 CNC")


# ===========================================================================
# P2-2 人机交互
# ===========================================================================
@component("P2-2", "人机交互")
def p2_2_hmi(B):
    t = obj("torso")
    x0 = B.TORSO_D / 2 + 0.007
    B.Part("hmi_touchscreen", B.MAT["screen"], t, coll="Electronics") \
        .box((0.004, 0.155, 0.085), loc=(x0 + 0.002, 0, 0.3)).done(
            bevel=0.001, spec="7\" 电容触摸屏 1024×600 IP54")
    B.Part("hmi_touchscreen_glass", B.MAT["glass"], t, coll="Shell") \
        .box((0.001, 0.16, 0.09), loc=(x0 + 0.0045, 0, 0.3)).done(
            spec="钢化玻璃盖板 1.1 mm")
    zt = B.TORSO_H - 0.01
    for nm, y, mat, sp in (("start", 0.06, "led_green", "带灯按钮 φ16 绿 启动"),
                           ("reset", 0.09, "led_blue", "带灯按钮 φ16 蓝 复位")):
        B.Part(f"hmi_button_{nm}_base", B.MAT["black"], t, coll="Structure") \
            .cyl(0.011, 0.008, loc=(-0.055, y, zt + 0.004), seg=24).done()
        B.Part(f"hmi_button_{nm}", B.MAT[mat], t, coll="Sensors") \
            .cyl(0.008, 0.006, loc=(-0.055, y, zt + 0.011), seg=24).done(spec=sp)
    B.Part("hmi_buzzer", B.MAT["black"], t, coll="Electronics") \
        .cyl(0.006, 0.01, loc=(0.05, -0.03, 0.258), seg=20).done(
            spec="有源蜂鸣器 85 dB 24 V")


# ===========================================================================
# P2-3 通信
# ===========================================================================
@component("P2-3", "通信")
def p2_3_comms(B):
    b = obj("base")
    zt = B.DECK_TOP
    B.Part("gnss_antenna", B.MAT["black"], b, coll="Sensors") \
        .cyl(0.03, 0.006, loc=(0.25, -0.2, zt + 0.025), seg=32) \
        .sph(0.03, loc=(0.25, -0.2, zt + 0.0355), scale=(1, 1, 0.45), seg=24).done(
            smooth=True, spec="GNSS RTK 蘑菇头天线 L1/L2/L5")
    t = obj("torso")
    fp = B.Part("torso_fpc_antennas", B.MAT["copper"], t, coll="Electronics")
    for sy in (-1, 1):
        for z in (0.2, 0.33):
            fp.box((0.05, 0.0005, 0.03), loc=(0.0, sy * 0.155, z))
    fp.done(qty=4, spec="FPC 天线 5G ×2 / Wi-Fi 6 ×2")
    B.Part("wireless_estop_receiver", B.MAT["yellow"], b, coll="Electronics") \
        .box((0.05, 0.035, 0.02), loc=(-0.12, 0.08, 0.215)).done(
            bevel=0.002, spec="2.4 GHz 无线急停接收器 PL d")
    B.Part("wireless_estop_antenna", B.MAT["black"], b, coll="Electronics") \
        .cyl(0.003, 0.05, loc=(-0.135, 0.08, 0.25), seg=12).done()


# ===========================================================================
# P2-5 肩部安装座
# ===========================================================================
@component("P2-5", "肩部安装座")
def p2_5_shoulder(B):
    t = obj("torso")
    # 肩部坐标系（s=+1 时，实测）：J1 壳体 R50、y −14~59；后盖 y −19.6~−12.4；
    # 后盖螺栓 y ≥ −18.8；接插件 y ≥ −22.6（x 20~35）；肩梁端面 y = −25
    # 结构：抱箍（套 J1 壳体）+ 4 根轴向筋（45° 方向，R50~56）+ 端面法兰（贴肩梁端面）
    for side, s in (("L", 1), ("R", -1)):
        sh = obj(f"arm_{side}_shoulder")
        R = B.ACT_MODELS[B.ARM_MODELS[0]][0]
        yax = "Y" if s > 0 else "-Y"
        seat = B.Part(f"shoulder_mount_{side}", B.MAT["alu"], sh, coll="Structure")
        seat.ring(R, R + 0.006, 0.022, loc=(0, s * 0.001, 0), axis=yax, seg=48)
        for a in (45, 135, 225, 315):
            sector(seat, "Y", R, R + 0.006, s * -0.010, s * -0.023, a - 8, a + 8, 2)
        seat.ring(0.040, R + 0.006, 0.002, loc=(0, s * -0.024, 0), axis=yax, seg=48)
        B.iface(seat.done(spec="肩座 6061-T6 CNC（抱箍 + 轴向筋 + 端面法兰）"),
                f"arm_{side}_J1_shoulder_pitch")
        # 法兰 → 肩梁端面 M5 ×4（R54，0/90/180/270°，避开轴向筋和后盖）
        B.screws(f"shoulder_mount_{side}_screws", sh,
                 [(0.054 * math.cos(math.radians(a)), s * -0.023,
                   0.054 * math.sin(math.radians(a))) for a in (0, 90, 180, 270)],
                 yax, 0.005)
    B.Part("torso_gussets", B.MAT["alu"], t, coll="Structure") \
        .box((0.0225, 0.006, 0.05), loc=(-0.05125, 0.055, B.SHOULDER_Z - 0.045)) \
        .box((0.0225, 0.006, 0.05), loc=(-0.05125, -0.055, B.SHOULDER_Z - 0.045)).done(
            qty=2, spec="肩梁三角加强板 6061 6 mm")


# ===========================================================================
# P2-4 可换末端 + P3 配套设备（Accessories 集合，单独 BOM，不计整机）
# ===========================================================================
def _iso9409(B, name, parent, loc):
    B.Part(name + "_flange", B.MAT["alu_dark"], parent, coll="Accessories") \
        .cyl(0.025, 0.01, loc=loc, seg=40).done(bevel=0.001,
                                               spec="ISO 9409-1-50-4-M6 工具侧法兰")


def _gripper(B, parent, loc):
    x, y, z = loc
    _iso9409(B, "acc_gripper", parent, (x, y, z + 0.005))
    B.Part("acc_gripper_body", B.MAT["alu"], parent, coll="Accessories") \
        .rbox((0.05, 0.1, 0.06), 0.008, loc=(x, y, z - 0.03)).done(
            spec="电动平行夹爪 行程 0–80 mm / 夹持力 140 N")
    B.Part("acc_gripper_rails", B.MAT["steel"], parent, coll="Accessories") \
        .box((0.012, 0.11, 0.006), loc=(x - 0.012, y, z - 0.064)) \
        .box((0.012, 0.11, 0.006), loc=(x + 0.012, y, z - 0.064)).done(qty=2)
    fg = B.Part("acc_gripper_fingers", B.MAT["alu_dark"], parent, coll="Accessories")
    for sy in (-1, 1):
        fg.box((0.03, 0.01, 0.06), loc=(x, y + sy * 0.03, z - 0.097))
    fg.done(bevel=0.001, qty=2)


def _vacuum(B, parent, loc):
    x, y, z = loc
    _iso9409(B, "acc_vacuum", parent, (x, y, z + 0.005))
    B.Part("acc_vacuum_generator", B.MAT["alu"], parent, coll="Accessories") \
        .box((0.04, 0.04, 0.04), loc=(x, y, z - 0.02)).done(
            bevel=0.002, spec="电动真空发生器 −80 kPa")
    B.Part("acc_vacuum_frame", B.MAT["alu_dark"], parent, coll="Accessories") \
        .box((0.12, 0.012, 0.008), loc=(x, y, z - 0.044)) \
        .box((0.012, 0.12, 0.008), loc=(x, y, z - 0.044)).done()
    cup = B.Part("acc_vacuum_cups", B.MAT["rubber"], parent, coll="Accessories")
    for cx, cy, _ in B.radial(4, 0.05):
        cup.cyl(0.003, 0.02, loc=(x + cx, y + cy, z - 0.058), seg=12)
        cup.cone(0.006, 0.014, 0.012, loc=(x + cx, y + cy, z - 0.074), seg=24)
    cup.done(qty=4, spec="波纹吸盘 φ28 硅胶")


@component("P2-4", "可换末端")
def p2_4_end_effectors(B):
    rack = B.helper("acc_tool_rack_frame", None, (0.0, 0.95, 0.0))
    rack["wdh_acc"] = True
    _build_tool_rack(B, rack)
    _gripper(B, rack, (-0.12, 0.0, 0.86))
    _vacuum(B, rack, (0.12, 0.0, 0.86))


def _build_tool_rack(B, rack):
    fr = B.Part("acc_tool_rack", B.MAT["alu"], rack, coll="Accessories")
    for x in (-0.25, 0.25):
        for y in (-0.12, 0.12):
            fr.box((0.03, 0.03, 1.0), loc=(x, y, 0.5))
    for z in (0.5, 0.9):
        fr.box((0.53, 0.27, 0.012), loc=(0, 0, z))
    fr.done(bevel=0.002, spec="工具架 铝型材 30×30")
    cr = B.Part("acc_tool_cradles", B.MAT["alu_dark"], rack, coll="Accessories")
    for x in (-0.12, 0.12):
        cr.ring(0.026, 0.034, 0.04, loc=(x, 0, 0.926), seg=40)
    cr.done(qty=2, spec="ISO 9409 工具托座")


@component("P3", "配套设备")
def p3_accessories(B):
    L = B.BASE_L
    # 自动充电桩：触点与底盘回充触点同高同距（z = BASE_Z0 + 0.10，y = ±0.04）
    dock = B.helper("acc_charging_dock_frame", None, (-L / 2 - 0.022 - 0.3, 0, 0))
    zc = B.BASE_Z0 + 0.1
    B.Part("acc_charging_dock_cabinet", B.MAT["shell"], dock, coll="Accessories") \
        .rbox((0.2, 0.4, 0.5), 0.03, loc=(-0.1, 0, 0.25)).done(
            spec="自动充电桩 48 V / 30 A 钣金机柜")
    B.Part("acc_charging_dock_contacts", B.MAT["gold"], dock, coll="Accessories") \
        .box((0.02, 0.05, 0.02), loc=(0.01, 0.04, zc)) \
        .box((0.02, 0.05, 0.02), loc=(0.01, -0.04, zc)).done(
            qty=2, spec="弹簧浮动触点 镀金")
    B.Part("acc_charging_dock_led", B.MAT["led_green"], dock, coll="Accessories") \
        .box((0.004, 0.2, 0.01), loc=(0.001, 0, 0.42)).done()
    # 无线急停遥控器（工具架上层）
    rack = bpy.data.objects.get("acc_tool_rack_frame")
    if rack is None:
        rack = B.helper("acc_tool_rack_frame", None, (0.0, 0.95, 0.0))
        _build_tool_rack(B, rack)
    B.Part("acc_wireless_estop_body", B.MAT["yellow"], rack, coll="Accessories") \
        .rbox((0.06, 0.1, 0.03), 0.012, loc=(0.2, 0.06, 0.921)).done(
            spec="无线急停遥控器 2.4 GHz PL d")
    B.Part("acc_wireless_estop_button", B.MAT["red"], rack, coll="Accessories") \
        .cyl(0.016, 0.016, loc=(0.2, 0.08, 0.944), seg=24).done()
    B.Part("acc_wireless_estop_enable", B.MAT["black"], rack, coll="Accessories") \
        .box((0.02, 0.012, 0.006), loc=(0.2, 0.035, 0.939)).done(spec="三段使能键")
    # 遥操作主手：桌面底座 + 2 × 7 自由度主手臂（简化连杆）
    tp = B.helper("acc_teleop_frame", None, (1.1, -0.9, 0))
    B.Part("acc_teleop_desk", B.MAT["alu_dark"], tp, coll="Accessories") \
        .box((0.7, 0.45, 0.03), loc=(0, 0, 0.735)) \
        .box((0.04, 0.4, 0.72), loc=(-0.3, 0, 0.36)) \
        .box((0.04, 0.4, 0.72), loc=(0.3, 0, 0.36)).done(bevel=0.003)
    for sy in (-1, 1):
        a = B.Part(f"acc_teleop_master_{'L' if sy > 0 else 'R'}", B.MAT["alu"], tp,
                   coll="Accessories")
        y = sy * 0.12
        a.cyl(0.04, 0.03, loc=(0, y, 0.765), seg=32)
        a.cyl(0.02, 0.18, loc=(0, y, 0.87), seg=20)
        a.sph(0.025, loc=(0, y, 0.96))
        a.cyl(0.016, 0.16, loc=(-0.08, y, 0.96), axis="X", seg=20)
        a.sph(0.02, loc=(-0.16, y, 0.96))
        a.cyl(0.014, 0.12, loc=(-0.16, y, 0.9), seg=20)
        a.cyl(0.018, 0.08, loc=(-0.16, y, 0.83), axis="X", seg=20)
        a.done(smooth=True, spec="7 自由度主手臂 (同构缩比 1:1.6) + 力反馈")


# ===========================================================================
# R10 外观细节（iterations/R10_cosmetics.md）：屏幕 UI、表情、警示带、标识、灯效
# ===========================================================================
def _skip(ob):
    ob["wdh_bom_skip"] = True
    return ob


def _breathe(mat, base, amp, speed):
    """发光强度随帧呼吸（简单表达式，后台渲染无需启用 Python 驱动）。"""
    b = mat.node_tree.nodes.get("Principled BSDF") if mat and mat.node_tree else None
    if b is None or "Emission Strength" not in b.inputs:
        return
    fc = b.inputs["Emission Strength"].driver_add("default_value")
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = f"{base}+{amp}*sin(frame*{speed})"


@component("R10", "外观细节")
def r10_cosmetics(B):
    t = obj("torso")
    # 胸前触摸屏 UI（屏幕前表面 x = TORSO_D/2 + 0.011，玻璃 0.011–0.012）
    if bpy.data.objects.get("hmi_touchscreen"):
        xs = B.TORSO_D / 2 + 0.0113
        _skip(B.label("hmi_ui_title", t, "WDH-1", (xs, -0.035, 0.322), face="+X",
                      size=0.016, mat="led_white", depth=0.0001))
        _skip(B.label("hmi_ui_status", t, "READY", (xs, -0.035, 0.300), face="+X",
                      size=0.011, mat="led_green", depth=0.0001))
        _skip(B.label("hmi_ui_info", t, "LIFT 0 mm   PAYLOAD 0.0 kg", (xs, 0.0, 0.272),
                      face="+X", size=0.0065, mat="led_white", depth=0.0001))
        bat = B.Part("hmi_ui_battery", B.MAT["led_green"], t, coll="Labels")
        for i in range(4):
            bat.box((0.0002, 0.007, 0.012), loc=(xs, 0.035 + i * 0.009, 0.31))
        bat.box((0.0002, 0.003, 0.005), loc=(xs, 0.035 + 4 * 0.009 - 0.002, 0.31))
        _skip(bat.done())
    # 表情屏笑脸（面罩内，OLED 前表面 x 0.069）
    if bpy.data.objects.get("face_oled"):
        hd = obj("head")
        sm = B.Part("face_smile", B.MAT["led_white"], hd, coll="Labels")
        for i in range(9):
            y = -0.024 + i * 0.006
            z = -0.049 + 0.006 * (y / 0.024) ** 2
            sm.cyl(0.0014, 0.0004, loc=(0.0692, y, z), axis="X", seg=10)
        _skip(sm.done())
    # 防撞条黄黑警示带（防撞条正面 x = ±0.41，倒角 8 mm → 平面高 14 mm）
    b = obj("base")
    zb = B.BASE_Z0 + 0.03
    xf = B.BASE_L / 2 + 0.035 + 0.015
    W = B.BASE_W + 0.05 - 0.03
    for sx, nm in ((1, "front"), (-1, "rear")):
        B.Part(f"bumper_hazard_{nm}", B.MAT["yellow"], b, coll="Labels") \
            .box((0.0006, W, 0.012), loc=(sx * (xf + 0.0003), 0, zb)).done(
                spec="黄黑警示反光带 ISO 3864")
        st = B.Part(f"bumper_hazard_{nm}_stripes", B.MAT["black"], b, coll="Labels")
        n = int(W / 0.03)
        for i in range(n):
            st.box((0.0003, 0.007, 0.0115),
                   loc=(sx * (xf + 0.00075), -W / 2 + 0.015 + i * 0.03, zb),
                   rot=(sx * 35, 0, 0))
        _skip(st.done())
    # 手臂 L / R 标识 + 上臂壳分型线
    for side, s in (("L", 1), ("R", -1)):
        j3 = obj(f"arm_{side}_J3_upperarm_yaw")
        _skip(B.label(f"arm_{side}_side_mark", j3, side, (0, s * 0.0473, -0.055),
                      face="+Y" if s > 0 else "-Y", size=0.03, mat="orange",
                      depth=0.0003))
        _skip(B.Part(f"arm_{side}_upperarm_parting", B.MAT["chip"], j3, coll="Labels")
              .ring(0.0469, 0.0474, 0.0012, loc=(0, 0, -0.095), seg=40).done())
    # 躯干侧面 Logo
    for sy, face in ((1, "+Y"), (-1, "-Y")):
        _skip(B.label(f"torso_side_logo_{'L' if sy > 0 else 'R'}", t, "WDH-1",
                      (0, sy * (B.TORSO_W / 2 + 0.0004), 0.25), face=face, size=0.022,
                      mat="alu_dark", depth=0.0003))
    # 灯效：蓝色灯带 / 绿色状态灯呼吸（周期约 42 / 63 帧）
    _breathe(B.MAT.get("led_blue"), 7.0, 3.0, 0.15)
    _breathe(B.MAT.get("led_green"), 4.0, 1.5, 0.1)
