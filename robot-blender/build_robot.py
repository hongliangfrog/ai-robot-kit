"""
WDH-1 轮式双臂人形机器人：Blender 程序化建模脚本（外观 + 内部机械/电子结构）

用法:
    blender -b -P build_robot.py                 # 生成 .blend + BOM + 关节表 + 汇总
    blender -b -P build_robot.py -- --render     # 额外渲染 PNG
    blender -b -P build_robot.py -- --solid      # 外壳不透明
    blender -b -P build_robot.py -- --check      # 干涉检查报告
    blender -b -P build_robot.py -- --export     # URDF + STL + GLB
    blender -b -P build_robot.py -- --explode    # 外壳爆炸图 .blend
    blender -b -P build_robot.py -- --views      # 正交三视图
    blender -b -P build_robot.py -- --section    # XZ 中面剖视图
    blender -b -P build_robot.py -- --shots      # R9 六机位特写
    blender -b -P build_robot.py -- --cutaway    # R11 关节模组剖切 / 爆炸特写
    blender -b -P build_robot.py -- --turntable [--frames 96]   # R9 转台 MP4
    blender -b -P build_robot.py -- --report     # R12 汇总 HTML
    画面选项: --look studio|warehouse|plain  --cycles  --samples N  --draft
    展示图 (R13–R23): --callouts --dims --workspace --systems --stability --liveries
                      --storyboard --xray --explode-all --night --poster；--showcase 全部
    涂装: --livery classic|graphite|industrial|medical|stealth
    blender -b -P build_robot.py -- --all        # 以上全部
    blender -b -P build_robot.py -- --config cfg.json   # 覆盖姿态/透明度
    blender -b -P build_robot.py -- --detail P0-3,P0-4  # 只应用部分 R5 组件（默认全部）
    blender -b -P build_robot.py -- --no-detail         # 不应用 R5 组件（R4 基线）
    blender -P build_robot.py                    # GUI 中打开查看

坐标: X 前, Y 左, Z 上, 单位 m。每个关节是一个 Empty（带限位约束），旋转即可改姿态。
"""
import bpy
import bmesh
import importlib
import json
import math
import os
import sys
from mathutils import Matrix, Vector, Euler

# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SMOKE = "--smoke" in ARGS          # R25：全功能冒烟（低分辨率、4 采样、12 帧）
if SMOKE:
    ARGS += ["--render", "--shots", "--cutaway", "--showcase", "--draft", "--report",
             "--samples", "4"]
ALL = "--all" in ARGS
DO_RENDER = ALL or "--render" in ARGS
DO_CHECK = ALL or "--check" in ARGS
DO_EXPORT = ALL or "--export" in ARGS
DO_EXPLODE = ALL or "--explode" in ARGS
DO_VIEWS = ALL or "--views" in ARGS
DO_SECTION = ALL or "--section" in ARGS     # R5：XZ 中面剖视图
SOLID = "--solid" in ARGS
SHELL_ALPHA = 1.0 if SOLID else 0.22

try:
    OUT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    OUT_DIR = os.getcwd()
if OUT_DIR not in sys.path:
    sys.path.insert(0, OUT_DIR)
import wdh1_eng as eng  # noqa: E402
import wdh1_detail as detail  # noqa: E402
import wdh1_visual as visual  # noqa: E402
import wdh1_showcase as showcase  # noqa: E402
importlib.reload(eng)   # GUI 中重复运行时刷新
importlib.reload(detail)
importlib.reload(visual)
importlib.reload(showcase)
SHOW = showcase.parse_args(ARGS)       # R18：--livery NAME
showcase._extend_tasks()               # R31–R37 展示项并入调度表
DO_SHOWCASE = ALL or "--showcase" in ARGS or any(
    f in ARGS for f, _, _ in showcase.TASKS)
VIS = visual.parse_args(ARGS)          # R6–R9：--look / --cycles / --samples / --draft / --frames
DO_SHOTS = ALL or "--shots" in ARGS
DO_TURNTABLE = "--turntable" in ARGS   # 较慢，不含在 --all
DO_CUTAWAY = ALL or "--cutaway" in ARGS
DO_REPORT = ALL or "--report" in ARGS
DO_VISUAL = (DO_SHOTS or DO_TURNTABLE or DO_CUTAWAY or ALL or "--render" in ARGS
             or "--look" in ARGS or "--livery" in ARGS or "--showcase" in ARGS
             or any(f in ARGS for f, _, _ in showcase.TASKS) or not bpy.app.background)
DETAIL_SEL = detail.parse_args(ARGS)   # R5：--detail P0-3,P0-4 / --no-detail

import wdh1_variants as variants  # noqa: E402
import wdh1_family as family  # noqa: E402
importlib.reload(variants)
importlib.reload(family)
VARIANT = variants.get(ARGS)           # R40：--variant wdh1-diff 等
SRC_DIR = OUT_DIR
if VARIANT["name"] != variants.DEFAULT:   # 非默认变体：产物写到 variants/<名称>/
    OUT_DIR = os.path.join(SRC_DIR, "variants", VARIANT["name"])
    os.makedirs(OUT_DIR, exist_ok=True)

BLEND_PATH = os.path.join(OUT_DIR, "WDH1_wheeled_humanoid.blend")
EXPLODED_PATH = os.path.join(OUT_DIR, "WDH1_exploded.blend")
RENDER_PATH = os.path.join(OUT_DIR, "WDH1_render.png")
BOM_PATH = os.path.join(OUT_DIR, "WDH1_BOM.csv")
ACC_BOM_PATH = os.path.join(OUT_DIR, "WDH1_accessories_BOM.csv")
JOINTS_PATH = os.path.join(OUT_DIR, "WDH1_joints.csv")
ACTS_PATH = os.path.join(OUT_DIR, "WDH1_actuators.csv")
SUMMARY_PATH = os.path.join(OUT_DIR, "WDH1_summary.json")
CHECK_PATH = os.path.join(OUT_DIR, "WDH1_interference_report.txt")
URDF_DIR = os.path.join(OUT_DIR, "urdf")
GLB_PATH = os.path.join(OUT_DIR, "WDH1.glb")

# 默认姿态（角度单位: 度，lift 单位: m）
POSE = {
    "lift": 0.0,
    "steer": 0.0,
    "waist_yaw": 0.0,
    "waist_pitch": 8.0,
    "neck_yaw": 0.0,
    "neck_pitch": 10.0,
    # J1 肩俯仰, J2 肩横滚, J3 上臂偏航, J4 肘, J5 前臂偏航, J6 腕俯仰, J7 腕横滚
    "arm_L": [-30.0, 8.0, 0.0, -70.0, 0.0, -15.0, 0.0],
    "arm_R": [-30.0, -8.0, 0.0, -70.0, 0.0, -15.0, 0.0],
    "finger_curl": 18.0,
    # R5 P0-1：拇指绕自身长轴旋转（对掌），度
    "thumb_rot_L": 0.0,
    "thumb_rot_R": 0.0,
    # R43 折叠腿 [踝, 膝, 髋]（度），躯干竖直时取 [q, −2q, q]；R45 夹爪单指开度（m）
    "leg": [0.0, 0.0, 0.0],
    "grip": 0.02,
}


def load_config():
    """--config xxx.json: {"pose": {...}, "shell_alpha": 0.3}"""
    global SHELL_ALPHA
    if "--config" not in ARGS:
        return
    i = ARGS.index("--config")
    if i + 1 >= len(ARGS):
        print("[WDH-1] --config 缺少文件路径，已忽略")
        return
    path = ARGS[i + 1]
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    for k, v in cfg.get("pose", {}).items():
        if k not in POSE:
            print(f"[WDH-1] 未知姿态键 {k}，已忽略")
            continue
        POSE[k] = v
    if "shell_alpha" in cfg and not SOLID:
        SHELL_ALPHA = float(cfg["shell_alpha"])
    load_check_poses(cfg)
    print(f"[WDH-1] 已加载配置 {path}")


JREG = {}   # 姿态键 -> [(关节物体, "rot"/"loc", 轴索引, 零位)]

# 多姿态干涉检查（R4）。值为对 POSE 的覆盖，可在 config 的 check_poses 中增改。
ZERO_POSE = {"lift": 0.0, "steer": 0.0, "waist_yaw": 0.0, "waist_pitch": 0.0,
             "neck_yaw": 0.0, "neck_pitch": 0.0, "arm_L": [0.0] * 7,
             "arm_R": [0.0] * 7}
CHECK_POSES = {
    "当前姿态": {},
    "零位": ZERO_POSE,
    "升降最低": {"lift": -0.09},
    "升降最高": {"lift": 0.16},
    "肘部折叠": {"arm_L": [-30, 5, 0, -120, 0, 0, 0],
             "arm_R": [-30, -5, 0, -120, 0, 0, 0]},
    "双臂前伸": {"arm_L": [-90, 5, 0, 0, 0, 0, 0],
             "arm_R": [-90, -5, 0, 0, 0, 0, 0]},
    "双臂内收": {"arm_L": [-45, -15, 0, -90, 0, 0, 0],
             "arm_R": [-45, 15, 0, -90, 0, 0, 0]},
    "弯腰": {"waist_pitch": 60, "lift": -0.09},
    "低头转头": {"neck_pitch": 45, "neck_yaw": 90},
}


def load_check_poses(cfg):
    for k, v in cfg.get("check_poses", {}).items():
        CHECK_POSES[k] = v


# R40：按变体调整检查姿态与关节规则
if VARIANT["torso"] != "lift":        # 无升降：升降相关姿态去掉 lift 键
    for _k in ("升降最低", "升降最高"):
        CHECK_POSES.pop(_k, None)
    CHECK_POSES["弯腰"] = {"waist_pitch": 60}
if VARIANT["torso"] == "fold":
    CHECK_POSES.update(family.FOLD_POSES)
    ZERO_POSE["leg"] = [0.0, 0.0, 0.0]
for _r in family.JOINT_RULES:
    if _r not in eng.JOINT_RULES:
        eng.JOINT_RULES.append(_r)

load_config()

D = math.radians
AX = {  # 把局部 +Z 转到目标轴的欧拉角(度)
    "Z": (0, 0, 0), "-Z": (180, 0, 0),
    "X": (0, 90, 0), "-X": (0, -90, 0),
    "Y": (-90, 0, 0), "-Y": (90, 0, 0),
}

# ---------------------------------------------------------------------------
# 场景清理与集合
# ---------------------------------------------------------------------------
def globals_ns():
    """把本模块全局命名空间包装成属性访问（供 wdh1_family 等构型模块使用）。"""
    from types import SimpleNamespace
    return SimpleNamespace(**globals())


def reset_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                 bpy.data.lights, bpy.data.cameras):
        for block in list(coll):
            coll.remove(block)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)


COLL = {}


def get_coll(name):
    if name not in COLL:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
        COLL[name] = c
    return COLL[name]


def link(ob, coll):
    get_coll(coll).objects.link(ob)


# ---------------------------------------------------------------------------
# 材质
# ---------------------------------------------------------------------------
def _set_input(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return


def make_mat(name, col, metal=0.0, rough=0.5, alpha=1.0, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    rgba = (col[0], col[1], col[2], 1.0)
    _set_input(b, ["Base Color"], rgba)
    _set_input(b, ["Metallic"], metal)
    _set_input(b, ["Roughness"], rough)
    if emit > 0:
        _set_input(b, ["Emission Color", "Emission"], rgba)
        _set_input(b, ["Emission Strength"], emit)
    if alpha < 1.0:
        _set_input(b, ["Alpha"], alpha)
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = "BLENDED"
        if hasattr(m, "blend_method"):
            try:
                m.blend_method = "BLEND"
            except TypeError:
                pass
        if hasattr(m, "shadow_method"):
            try:
                m.shadow_method = "HASHED"
            except TypeError:
                pass
        m.use_backface_culling = False
        if hasattr(m, "show_transparent_back"):
            m.show_transparent_back = False
    m.diffuse_color = (col[0], col[1], col[2], alpha)
    m.metallic = metal
    m.roughness = rough
    return m


MAT = {}


def add_bump(m, scale=400.0, strength=0.08, detail=4.0):
    """R4：微观凹凸（喷砂铝、哑光塑料、橡胶、碳纤维），仅影响渲染。"""
    nt = m.node_tree
    b = nt.nodes.get("Principled BSDF")
    if b is None or "Normal" not in b.inputs:
        return
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = detail
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = strength
    bp.inputs["Distance"].default_value = 0.0002
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])


def build_materials():
    spec = {
        "alu":          ((0.80, 0.81, 0.83), 1.0, 0.30),
        "alu_dark":     ((0.12, 0.12, 0.14), 0.8, 0.40),
        "steel":        ((0.62, 0.62, 0.64), 1.0, 0.22),
        "steel_dark":   ((0.25, 0.25, 0.27), 1.0, 0.35),
        "copper":       ((0.95, 0.45, 0.20), 1.0, 0.28),
        "magnet":       ((0.30, 0.30, 0.36), 0.9, 0.20),
        "pcb":          ((0.03, 0.32, 0.12), 0.0, 0.45),
        "chip":         ((0.02, 0.02, 0.02), 0.0, 0.30),
        "rubber":       ((0.02, 0.02, 0.02), 0.0, 0.90),
        "carbon":       ((0.03, 0.03, 0.035), 0.3, 0.22),
        "black":        ((0.03, 0.03, 0.03), 0.0, 0.50),
        "orange":       ((1.00, 0.35, 0.05), 0.0, 0.40),
        "yellow":       ((0.95, 0.75, 0.05), 0.0, 0.40),
        "red":          ((0.80, 0.03, 0.02), 0.0, 0.35),
        "cell":         ((0.08, 0.25, 0.75), 0.2, 0.35),
        "nickel":       ((0.75, 0.75, 0.72), 1.0, 0.25),
        "cable_black":  ((0.02, 0.02, 0.02), 0.0, 0.60),
        "cable_red":    ((0.70, 0.05, 0.03), 0.0, 0.50),
        "cable_orange": ((0.95, 0.40, 0.05), 0.0, 0.50),
        "cable_yellow": ((0.95, 0.80, 0.05), 0.0, 0.50),
        "gold":         ((0.95, 0.70, 0.25), 1.0, 0.25),
        "floor":        ((0.33, 0.34, 0.36), 0.0, 0.55),
    }
    for k, (c, mt, r) in spec.items():
        MAT[k] = make_mat(k, c, mt, r)
    MAT["shell"] = make_mat("shell", (0.93, 0.93, 0.94), 0.0, 0.35, SHELL_ALPHA)
    MAT["shell_metal"] = make_mat("shell_metal", (0.70, 0.72, 0.76), 0.8, 0.30,
                                  max(SHELL_ALPHA, 0.35))
    MAT["bellows"] = make_mat("bellows", (0.05, 0.05, 0.06), 0.0, 0.7,
                              max(SHELL_ALPHA, 0.5))
    MAT["glass"] = make_mat("glass", (0.01, 0.01, 0.02), 0.0, 0.05, 0.85)
    MAT["led_blue"] = make_mat("led_blue", (0.10, 0.60, 1.00), 0.0, 0.3, 1.0, 8.0)
    MAT["led_white"] = make_mat("led_white", (0.90, 0.95, 1.00), 0.0, 0.3, 1.0, 6.0)
    MAT["led_green"] = make_mat("led_green", (0.10, 1.00, 0.30), 0.0, 0.3, 1.0, 5.0)
    MAT["oled"] = make_mat("oled", (0.20, 0.70, 1.00), 0.0, 0.2, 1.0, 3.0)
    MAT["screen"] = make_mat("screen", (0.05, 0.12, 0.25), 0.0, 0.1, 1.0, 1.5)
    for k, sc, st in (("alu", 600, 0.05), ("alu_dark", 600, 0.05),
                      ("shell", 250, 0.04), ("rubber", 300, 0.15),
                      ("carbon", 900, 0.1), ("black", 400, 0.05)):
        add_bump(MAT[k], sc, st)


# ---------------------------------------------------------------------------
# 几何工具
# ---------------------------------------------------------------------------
def mtx(loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    T = Matrix.Translation(Vector(loc))
    R = Euler((D(rot[0]), D(rot[1]), D(rot[2])), "XYZ").to_matrix().to_4x4()
    S = Matrix.Diagonal(Vector((scale[0], scale[1], scale[2], 1.0)))
    return T @ R @ S


class Part:
    """一个物体 = 多个图元合并成的一个网格 + 一个材质。所有方法可链式调用。"""

    def __init__(self, name, mat, parent=None, loc=(0, 0, 0), rot=(0, 0, 0),
                 coll="Structure"):
        self.name, self.mat, self.parent = name, mat, parent
        self.loc, self.rot, self.coll = loc, rot, coll
        self.bm = bmesh.new()

    def _m(self, loc, rot, axis, scale=(1, 1, 1)):
        return mtx(loc, rot) @ mtx(rot=AX[axis]) @ mtx(scale=scale)

    def box(self, size, loc=(0, 0, 0), rot=(0, 0, 0)):
        bmesh.ops.create_cube(self.bm, size=1.0, matrix=mtx(loc, rot, size))
        return self

    def cone(self, r1, r2, h, loc=(0, 0, 0), rot=(0, 0, 0), axis="Z", seg=32,
             scale=(1, 1, 1)):
        bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False,
                              segments=seg, radius1=r1, radius2=r2, depth=h,
                              matrix=self._m(loc, rot, axis, scale))
        return self

    def cyl(self, r, h, loc=(0, 0, 0), rot=(0, 0, 0), axis="Z", seg=32,
            scale=(1, 1, 1)):
        return self.cone(r, r, h, loc, rot, axis, seg, scale)

    def sph(self, r, loc=(0, 0, 0), scale=(1, 1, 1), seg=24, rot=(0, 0, 0)):
        bmesh.ops.create_uvsphere(self.bm, u_segments=seg, v_segments=seg // 2,
                                  radius=r, matrix=mtx(loc, rot, scale))
        return self

    def rbox(self, size, r, loc=(0, 0, 0), rot=(0, 0, 0), n=6):
        """圆角矩形截面实体，沿局部 Z 拉伸（注塑盖板、面板）。"""
        m = mtx(loc, rot)
        w, d, h = size
        prof = _rrect(w, d, r, n)
        bot = [self.bm.verts.new(m @ Vector((x, y, -h / 2))) for x, y in prof]
        top = [self.bm.verts.new(m @ Vector((x, y, h / 2))) for x, y in prof]
        k = len(prof)
        for i in range(k):
            j = (i + 1) % k
            self.bm.faces.new((bot[i], bot[j], top[j], top[i]))
        self.bm.faces.new(top)
        self.bm.faces.new(list(reversed(bot)))
        return self

    def rtube(self, size, r, t, loc=(0, 0, 0), rot=(0, 0, 0), n=6):
        """圆角矩形薄壁管（注塑围板），外形 size，壁厚 t，上下端开口。"""
        m = mtx(loc, rot)
        w, d, h = size
        po = _rrect(w, d, r, n)
        pi = _rrect(w - 2 * t, d - 2 * t, max(r - t, 1e-4), n)
        bm, k = self.bm, len(po)
        ob_ = [bm.verts.new(m @ Vector((x, y, -h / 2))) for x, y in po]
        ot = [bm.verts.new(m @ Vector((x, y, h / 2))) for x, y in po]
        ib = [bm.verts.new(m @ Vector((x, y, -h / 2))) for x, y in pi]
        it = [bm.verts.new(m @ Vector((x, y, h / 2))) for x, y in pi]
        for i in range(k):
            j = (i + 1) % k
            bm.faces.new((ob_[i], ob_[j], ot[j], ot[i]))
            bm.faces.new((ib[j], ib[i], it[i], it[j]))
            bm.faces.new((ot[i], ot[j], it[j], it[i]))
            bm.faces.new((ib[i], ib[j], ob_[j], ob_[i]))
        return self

    def ring(self, ri, ro, h, loc=(0, 0, 0), rot=(0, 0, 0), axis="Z", seg=32,
             scale=(1, 1, 1)):
        m = self._m(loc, rot, axis, scale)
        bm, vs = self.bm, []
        prof = ((ro, -h / 2), (ro, h / 2), (ri, h / 2), (ri, -h / 2))
        for i in range(seg):
            a = 2 * math.pi * i / seg
            c, s = math.cos(a), math.sin(a)
            vs.append([bm.verts.new(m @ Vector((r * c, r * s, z))) for r, z in prof])
        for i in range(seg):
            a, b = vs[i], vs[(i + 1) % seg]
            for k in range(4):
                k2 = (k + 1) % 4
                bm.faces.new((a[k], b[k], b[k2], a[k2]))
        return self

    def torus(self, R, r, loc=(0, 0, 0), rot=(0, 0, 0), axis="Z", seg=32, seg2=12):
        m = self._m(loc, rot, axis)
        bm, vs = self.bm, []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            row = []
            for j in range(seg2):
                b = 2 * math.pi * j / seg2
                rr = R + r * math.cos(b)
                row.append(bm.verts.new(m @ Vector((rr * math.cos(a), rr * math.sin(a),
                                                    r * math.sin(b)))))
            vs.append(row)
        for i in range(seg):
            for j in range(seg2):
                i2, j2 = (i + 1) % seg, (j + 1) % seg2
                bm.faces.new((vs[i][j], vs[i2][j], vs[i2][j2], vs[i][j2]))
        return self

    def done(self, bevel=0.0, smooth=False, qty=None, spec=None):
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts[:], dist=1e-7)
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces[:])
        me = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(me)
        self.bm.free()
        ob = bpy.data.objects.new(self.name, me)
        me.materials.append(self.mat)
        link(ob, self.coll)
        ob.parent = self.parent
        ob.location = self.loc
        ob.rotation_euler = (D(self.rot[0]), D(self.rot[1]), D(self.rot[2]))
        if smooth:
            if hasattr(me, "shade_smooth"):
                me.shade_smooth()
            else:
                me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
            es = ob.modifiers.new("EdgeSplit", "EDGE_SPLIT")
            es.split_angle = D(35)
        if bevel > 0:
            bv = ob.modifiers.new("Bevel", "BEVEL")
            bv.width = bevel
            bv.segments = 3
            bv.limit_method = "ANGLE"
        if qty:
            ob["wdh_qty"] = int(qty)
        if spec:
            ob["wdh_spec"] = spec
        return ob


def _rrect(w, d, r, n=6):
    """圆角矩形轮廓点（逆时针），每个圆角 n 段。"""
    r = max(1e-4, min(r, w / 2 - 1e-5, d / 2 - 1e-5))
    cx, cy = w / 2 - r, d / 2 - r
    pts = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        a0 = k * math.pi / 2
        for i in range(n + 1):
            a = a0 + (math.pi / 2) * i / n
            pts.append((sx * cx + r * math.cos(a), sy * cy + r * math.sin(a)))
    return pts


# 文字朝向：让字体平面朝向指定外法线方向，且从外侧看为正读
FACE_ROT = {"+X": (90, 0, 90), "-X": (90, 0, -90), "+Y": (90, 0, 180),
            "-Y": (90, 0, 0), "+Z": (0, 0, 0)}


def label(name, parent, text, loc, face="+X", size=0.02, mat="black",
          depth=0.0005, spec=None):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = text
    cu.size = size
    cu.extrude = depth
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.materials.append(MAT[mat])
    ob = bpy.data.objects.new(name, cu)
    link(ob, "Labels")
    ob.parent = parent
    ob.location = loc
    r = FACE_ROT[face]
    ob.rotation_euler = (D(r[0]), D(r[1]), D(r[2]))
    if spec:
        ob["wdh_spec"] = spec
    return ob


def screws(name, parent, pts, axis="Z", d=0.003, coll="Structure", spec=None):
    """内六角圆柱头螺钉外露头部。pts 为头部支承面中心，axis 为螺钉头朝外方向。"""
    v = mtx(rot=AX[axis]).to_3x3() @ Vector((0, 0, 1))
    hd, hh = 0.8 * d, 0.6 * d
    # R5 P1-1：头部下方加 ISO 7089 平垫圈（厚 0.17d），螺钉头相应外移
    wt = 0.17 * d if detail.enabled(DETAIL_SEL, "P1-1") else 0.0
    heads = Part(name, MAT["steel_dark"], parent, coll=coll)
    sock = Part(name + "_socket", MAT["chip"], parent, coll=coll)
    wash = Part(name + "_washers", MAT["steel"], parent, coll=coll) if wt else None
    for p in pts:
        p = Vector(p)
        if wash:
            wash.ring(0.53 * d, 1.1 * d, wt, loc=tuple(p + v * wt / 2), axis=axis, seg=20)
        p = p + v * wt
        heads.cyl(hd, hh, loc=tuple(p + v * hh / 2), axis=axis, seg=16)
        sock.cyl(0.45 * d, 0.0004, loc=tuple(p + v * (hh + 0.0001)), axis=axis, seg=6)
    ob = heads.done(qty=len(pts), spec=spec or f"ISO 4762 M{d * 1000:.0f}")
    if wash:
        wash.done(qty=len(pts), spec=f"ISO 7089 M{d * 1000:.0f} 平垫圈")
    so = sock.done()
    so["wdh_bom_skip"] = True
    return ob


def empty(name, parent, loc=(0, 0, 0), rot=(0, 0, 0), size=0.05, coll="Joints"):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = "ARROWS" if coll == "Joints" else "PLAIN_AXES"
    e.empty_display_size = size
    link(e, coll)
    e.parent = parent
    e.location = loc
    e.rotation_euler = (D(rot[0]), D(rot[1]), D(rot[2]))
    return e


def joint(name, parent, loc, rot=(0, 0, 0), size=0.05, key=None, axis=None,
          index=None, kind="rot"):
    """关节空物体。key/axis/index 用于把 POSE[key]（或 POSE[key][index]）映射到该关节，
    以便多姿态检查时重新摆姿态。"""
    e = empty(name, parent, loc, rot, size, "Joints")
    if key:
        base = e.location["XYZ".index(axis)] - (POSE[key] if kind == "loc" else 0.0)
        JREG.setdefault(key, []).append((e, kind, "XYZ".index(axis), index, base))
    return e


def set_pose(over):
    """按 POSE + over 设置所有已注册关节（over 为部分覆盖）。"""
    pose = dict(POSE)
    pose.update(over)
    for key, entries in JREG.items():
        val = pose.get(key)
        for ob, kind, ai, idx, base in entries:
            v = val[idx] if idx is not None else val
            if kind == "rot":
                r = list(ob.rotation_euler)
                r[ai] = D(v)
                ob.rotation_euler = r
            else:
                l = list(ob.location)
                l[ai] = base + v
                ob.location = l
    bpy.context.view_layer.update()


def helper(name, parent, loc, rot=(0, 0, 0), size=0.02):
    return empty(name, parent, loc, rot, size, "Helpers")


def cable(name, parent, pts, r=0.0025, mat="cable_black"):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 2
    cu.resolution_u = 10
    if hasattr(cu, "use_fill_caps"):
        cu.use_fill_caps = True
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(pts) - 1)
    for bp, p in zip(sp.bezier_points, pts):
        bp.co = p
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    cu.materials.append(MAT[mat])
    ob = bpy.data.objects.new(name, cu)
    link(ob, "Cables")
    ob.parent = parent
    return ob


def polyline(name, parent, pts, r, mat, coll="Structure"):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 1
    if hasattr(cu, "use_fill_caps"):
        cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (p[0], p[1], p[2], 1.0)
    cu.materials.append(MAT[mat])
    ob = bpy.data.objects.new(name, cu)
    link(ob, coll)
    ob.parent = parent
    return ob


def helix(name, parent, center, radius, z0, z1, turns, wire, mat,
          coll="Structure", ppt=16):
    n = max(2, int(turns * ppt))
    pts = []
    for i in range(n + 1):
        t = i / n
        a = 2 * math.pi * turns * t
        pts.append((center[0] + radius * math.cos(a),
                    center[1] + radius * math.sin(a),
                    z0 + (z1 - z0) * t))
    return polyline(name, parent, pts, wire, mat, coll)


def radial(n, radius, phase=0.0):
    """生成 (x, y, 角度deg) 列表，用于环形阵列。"""
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n + D(phase)
        out.append((radius * math.cos(a), radius * math.sin(a), math.degrees(a)))
    return out


# ---------------------------------------------------------------------------
# 一体化关节模组（沿局部 Z 轴，z<0 为后端/驱动侧，z>0 为输出侧）
# ---------------------------------------------------------------------------
# 关节模组系列（R4 系列化）: 型号 -> (外半径 m, 长度 m, 额定 Nm, 峰值 Nm, 减速比, 额定输出 rpm)
ACT_MODELS = {
    "WJ-130": (0.065, 0.085, 150, 300, 101, 20),
    "WJ-100": (0.050, 0.085, 90, 180, 101, 28),
    "WJ-80":  (0.042, 0.080, 48, 96, 101, 33),
    "WJ-60":  (0.035, 0.070, 20, 40, 101, 38),
    "WJ-50":  (0.030, 0.055, 9, 18, 51, 48),
}


def iface(obs, joint_name):
    """标记为某关节的设计接触面（输出法兰/U 型夹/销轴），干涉检查时不报该关节两侧的接触。"""
    if not isinstance(obs, (list, tuple)):
        obs = [obs]
    names = joint_name if isinstance(joint_name, (list, tuple)) else [joint_name]
    for ob in obs:
        cur = [c for c in str(ob.get("wdh_iface", "")).split(",") if c]
        for nm in names:
            if nm not in cur:
                cur.append(nm)
        ob["wdh_iface"] = ",".join(cur)
    return obs[0]


def flex(ob):
    """柔性件（波纹管等），不参与刚体干涉检查。"""
    ob["wdh_flex"] = True
    return ob


def actuator(name, parent, model, loc=(0, 0, 0), axis="Z", shell=True, drives=None):
    """一体化关节模组。model 为 ACT_MODELS 型号，零件按 型号/零件 归并进 BOM。
    drives 为该模组驱动的关节名（用于干涉检查的接口识别和关节表型号列）。"""
    R, L = ACT_MODELS[model][:2]
    root = helper(name + "_frame", parent, loc, AX[axis])
    root["wdh_act_model"] = model
    if drives:
        root["wdh_drives"] = drives
    z0, z1 = -L / 2, L / 2

    # 外壳（半透明金属壳）与后盖
    if shell:
        Part(name + "_housing", MAT["shell_metal"], root, coll="Shell") \
            .ring(R * 0.93, R, L * 0.86, loc=(0, 0, -L * 0.03), seg=48).done()
    Part(name + "_endcap", MAT["alu_dark"], root, coll="Actuators") \
        .cyl(R, L * 0.06, loc=(0, 0, z0 + L * 0.03), seg=48) \
        .ring(R * 0.25, R * 0.35, L * 0.03, loc=(0, 0, z0 - L * 0.01)).done()

    # 驱动 PCB（圆形）+ 芯片 + 电容
    zp = z0 + L * 0.10
    Part(name + "_driver_pcb", MAT["pcb"], root, coll="Electronics") \
        .ring(R * 0.22, R * 0.86, L * 0.015, loc=(0, 0, zp), seg=40).done()
    chips = Part(name + "_driver_chips", MAT["chip"], root, coll="Electronics")
    for x, y, a in radial(6, R * 0.55):
        chips.box((R * 0.22, R * 0.14, L * 0.02), loc=(x, y, zp + L * 0.015),
                  rot=(0, 0, a))
    chips.done()
    caps = Part(name + "_caps", MAT["steel"], root, coll="Electronics")
    for x, y, _ in radial(4, R * 0.72, 30):
        caps.cyl(R * 0.07, L * 0.06, loc=(x, y, zp + L * 0.04), seg=12)
    caps.done()

    # 磁编码器（码盘 + 读头）
    ze = z0 + L * 0.17
    Part(name + "_encoder_disc", MAT["magnet"], root, coll="Actuators") \
        .ring(R * 0.24, R * 0.5, L * 0.012, loc=(0, 0, ze), seg=40).done()
    Part(name + "_encoder_head", MAT["chip"], root, coll="Electronics") \
        .box((R * 0.15, R * 0.12, L * 0.03), loc=(R * 0.6, 0, ze)).done()

    # 失电制动器（衔铁 + 摩擦片 + 线圈）
    zb = z0 + L * 0.24
    Part(name + "_brake", MAT["steel_dark"], root, coll="Actuators") \
        .ring(R * 0.3, R * 0.78, L * 0.06, loc=(0, 0, zb), seg=40).done()
    Part(name + "_brake_coil", MAT["copper"], root, coll="Actuators") \
        .ring(R * 0.5, R * 0.7, L * 0.045, loc=(0, 0, zb), seg=32).done()

    # 无框力矩电机：定子铁芯 + 12 组绕组 + 转子磁钢
    zm, hm = z0 + L * 0.42, L * 0.24
    Part(name + "_stator", MAT["steel_dark"], root, coll="Actuators") \
        .ring(R * 0.62, R * 0.9, hm, loc=(0, 0, zm), seg=48).done()
    wind = Part(name + "_windings", MAT["copper"], root, coll="Actuators")
    for x, y, a in radial(12, R * 0.58):
        wind.box((R * 0.12, R * 0.2, hm * 1.12), loc=(x, y, zm), rot=(0, 0, a))
    wind.done(bevel=R * 0.02)
    Part(name + "_rotor", MAT["steel"], root, coll="Actuators") \
        .ring(R * 0.34, R * 0.46, hm, loc=(0, 0, zm), seg=40).done()
    mag = Part(name + "_magnets", MAT["magnet"], root, coll="Actuators")
    for x, y, a in radial(16, R * 0.48):
        mag.box((R * 0.04, R * 0.16, hm * 0.95), loc=(x, y, zm), rot=(0, 0, a))
    mag.done()

    # 中空轴（走线用）
    Part(name + "_hollow_shaft", MAT["steel"], root, coll="Actuators") \
        .ring(R * 0.2, R * 0.26, L * 0.9, loc=(0, 0, 0), seg=24).done()

    # 谐波减速器：波发生器（椭圆）+ 柔轮 + 刚轮
    zh, hh = z0 + L * 0.66, L * 0.16
    Part(name + "_wave_gen", MAT["steel"], root, coll="Actuators") \
        .cyl(R * 0.5, hh * 0.6, loc=(0, 0, zh), seg=40, scale=(1.08, 0.92, 1)) \
        .done()
    Part(name + "_flexspline", MAT["steel_dark"], root, coll="Actuators") \
        .ring(R * 0.54, R * 0.6, hh, loc=(0, 0, zh), seg=48) \
        .cone(R * 0.6, R * 0.3, hh * 0.6, loc=(0, 0, zh - hh * 0.75), seg=48).done()
    Part(name + "_circspline", MAT["steel"], root, coll="Actuators") \
        .ring(R * 0.6, R * 0.82, hh * 0.8, loc=(0, 0, zh), seg=48).done()
    teeth = Part(name + "_teeth", MAT["steel"], root, coll="Actuators")
    for x, y, a in radial(40, R * 0.6):
        teeth.box((R * 0.03, R * 0.035, hh * 0.8), loc=(x, y, zh), rot=(0, 0, a))
    teeth.done()

    # 交叉滚子轴承：外圈 + 内圈 + 交错 45° 滚子
    zr, hr = z0 + L * 0.84, L * 0.1
    Part(name + "_xrb_outer", MAT["steel"], root, coll="Actuators") \
        .ring(R * 0.8, R * 0.96, hr, loc=(0, 0, zr), seg=48).done()
    Part(name + "_xrb_inner", MAT["steel"], root, coll="Actuators") \
        .ring(R * 0.45, R * 0.66, hr, loc=(0, 0, zr), seg=48).done()
    rol = Part(name + "_xrb_rollers", MAT["steel_dark"], root, coll="Actuators")
    for i, (x, y, a) in enumerate(radial(24, R * 0.73)):
        tilt = 45 if i % 2 == 0 else -45
        rol.cyl(R * 0.05, R * 0.1, loc=(x, y, zr), rot=(0, tilt, a),
                axis="X", seg=10)
    rol.done()

    # 输出法兰 + 螺栓
    Part(name + "_output_flange", MAT["alu"], root, coll="Actuators") \
        .ring(R * 0.22, R * 0.72, L * 0.07, loc=(0, 0, z1 - L * 0.035), seg=48) \
        .done(bevel=R * 0.015)
    bolts = Part(name + "_bolts", MAT["steel_dark"], root, coll="Actuators")
    for x, y, _ in radial(8, R * 0.56):
        bolts.cyl(R * 0.045, L * 0.03, loc=(x, y, z1 + L * 0.005), seg=6)
    for x, y, _ in radial(12, R * 0.9, 15):
        bolts.cyl(R * 0.035, L * 0.02, loc=(x, y, z0 - L * 0.005), seg=6)
    bolts.done(qty=20, spec=f"ISO 4762 M{max(2, round(R * 60)):.0f}")

    # 动力 + EtherCAT 双接插件（后盖侧）
    cz = z0 - L * 0.03
    Part(name + "_connectors", MAT["black"], root, coll="Electronics") \
        .box((R * 0.28, R * 0.2, L * 0.06), loc=(R * 0.55, R * 0.2, cz)) \
        .cyl(R * 0.09, L * 0.06, loc=(R * 0.55, -R * 0.2, cz), seg=16) \
        .done(bevel=R * 0.01, qty=2)

    # R4：输出端骨架油封 + 绕组 NTC 测温
    Part(name + "_oil_seal", MAT["rubber"], root, coll="Actuators") \
        .ring(R * 0.72, R * 0.8, L * 0.04, loc=(0, 0, z1 - L * 0.02), seg=48).done(
            spec="骨架油封 NBR")
    Part(name + "_ntc", MAT["chip"], root, coll="Electronics") \
        .box((R * 0.06, R * 0.1, L * 0.05), loc=(R * 0.76, 0, zm + hm * 0.62)).done(
            spec="NTC 10K 绕组测温")

    # 模组内零件统一按型号归并（BOM 按 型号_零件 计数，如 WJ-100_stator）
    for ch in root.children:
        suffix = ch.name[len(name) + 1:] if ch.name.startswith(name + "_") else ch.name
        ch["wdh_group"] = f"{model}_{suffix}"
        ch["wdh_act"] = model
        if drives:
            iface(ch, drives)
    return root


# ---------------------------------------------------------------------------
# 底盘
# ---------------------------------------------------------------------------
BASE_L, BASE_W, BASE_H = (0.72 * VARIANT["base_scale"], 0.58 * VARIANT["base_scale"],
                          0.30)     # R47：底盘长宽按变体系数缩放
WHEEL_R, WHEEL_W = 0.085, 0.06
BASE_Z0 = 0.05          # 底板离地高度
DECK_TOP = BASE_Z0 + BASE_H


def swerve_module(name, parent, x, y):
    mz = 0.2                                   # 舵轮安装面高度
    m = helper(name, parent, (x, y, mz))
    # R4：吊装支架（舵轮模组吊在顶甲板下，顶板上表面 = 甲板下表面）
    hz = DECK_TOP - mz
    Part(name + "_hanger", MAT["alu"], m, coll="Structure") \
        .box((0.09, 0.12, 0.008), loc=(-0.005, 0, 0.034)) \
        .box((0.02, 0.012, hz - 0.038), loc=(-0.03, 0.05, (hz + 0.038) / 2)) \
        .box((0.02, 0.012, hz - 0.038), loc=(-0.03, -0.05, (hz + 0.038) / 2)) \
        .box((0.07, 0.12, 0.008), loc=(-0.025, 0, hz - 0.004)).done(bevel=0.001)
    # 转向电机 + 行星减速器（竖直）
    Part(name + "_steer_motor", MAT["alu_dark"], m, coll="Actuators") \
        .cyl(0.032, 0.07, loc=(0.06, 0, 0.09), seg=32) \
        .cyl(0.028, 0.02, loc=(0.06, 0, 0.045), seg=32).done(
            bevel=0.003, spec="转向伺服 200 W + 行星减速 1:20")
    Part(name + "_steer_pinion", MAT["steel"], m, coll="Actuators") \
        .cyl(0.012, 0.02, loc=(0.06, 0, 0.025), seg=16).done()
    # 回转支承（带外齿圈）
    Part(name + "_slew_ring", MAT["steel"], m, coll="Actuators") \
        .ring(0.035, 0.05, 0.02, loc=(0, 0, 0.02), seg=48).done()
    gear = Part(name + "_slew_teeth", MAT["steel"], m, coll="Actuators")
    for gx, gy, a in radial(36, 0.052):
        gear.box((0.006, 0.004, 0.018), loc=(gx, gy, 0.02), rot=(0, 0, a))
    gear.done()

    # R4：转向零位接近开关 + 感应块
    Part(name + "_home_sensor", MAT["steel"], m, coll="Sensors") \
        .cyl(0.006, 0.03, loc=(-0.064, 0, 0.03), seg=16).done(
            spec="M12 电感式接近开关 PNP")
    steer = joint(name + "_steer", m, (0, 0, 0), (0, 0, POSE["steer"]), 0.04,
                  key="steer", axis="Z")
    Part(name + "_home_flag", MAT["steel_dark"], steer, coll="Structure") \
        .box((0.012, 0.01, 0.006), loc=(-0.064, 0, 0.009)).done()   # 外缘 R58 > 齿顶 R55
    # 叉架
    fork = Part(name + "_fork", MAT["alu"], steer, coll="Structure")
    fork.box((0.09, 0.1, 0.012), loc=(0, 0, 0.0))
    for s in (-1, 1):
        fork.box((0.05, 0.01, 0.13), loc=(0, s * (WHEEL_W / 2 + 0.012), -0.06))
    fork.done(bevel=0.002)
    # 减震器（两侧弹簧 + 阻尼杆）
    for s in (-1, 1):
        py = s * (WHEEL_W / 2 + 0.028)
        Part(f"{name}_damper_{s}", MAT["steel_dark"], steer, coll="Structure") \
            .cyl(0.006, 0.07, loc=(-0.02, py, -0.035), seg=12) \
            .cyl(0.01, 0.03, loc=(-0.02, py, -0.06), seg=12).done()
        helix(f"{name}_spring_{s}", steer, (-0.02, py), 0.012, -0.07, 0.0, 7,
              0.0018, "yellow")

    # 轮毂电机：定子、绕组、轮毂、轮胎
    wz = WHEEL_R - mz
    wheel = joint(name + "_wheel", steer, (0, 0, wz), (0, 0, 0), 0.04)
    Part(name + "_tire", MAT["rubber"], wheel, coll="Structure") \
        .torus(WHEEL_R - 0.018, 0.02, axis="Y", seg=48, seg2=16) \
        .done(smooth=True)
    tread = Part(name + "_tread", MAT["rubber"], wheel, coll="Structure")
    for tx, tz, a in radial(30, WHEEL_R - 0.001):
        tread.box((0.008, WHEEL_W * 0.7, 0.004), loc=(tx, 0, tz), rot=(0, -a + 90, 0))
    tread.done()
    Part(name + "_hub", MAT["alu"], wheel, coll="Structure") \
        .ring(WHEEL_R * 0.55, WHEEL_R - 0.03, WHEEL_W * 0.9, axis="Y", seg=48) \
        .done(bevel=0.002)
    Part(name + "_hub_stator", MAT["steel_dark"], wheel, coll="Actuators") \
        .ring(0.012, WHEEL_R * 0.5, WHEEL_W * 0.6, axis="Y", seg=40).done()
    hw = Part(name + "_hub_windings", MAT["copper"], wheel, coll="Actuators")
    for hx, hz, a in radial(18, WHEEL_R * 0.42):
        hw.box((0.008, WHEEL_W * 0.62, 0.012), loc=(hx, 0, hz), rot=(0, -a, 0))
    hw.done()
    iface(Part(name + "_axle", MAT["steel"], wheel, coll="Structure")
          .cyl(0.01, WHEEL_W + 0.05, axis="Y", seg=16).done(), name + "_wheel")
    Part(name + "_hub_cap", MAT["alu_dark"], wheel, coll="Structure") \
        .cyl(WHEEL_R * 0.3, 0.006, loc=(0, WHEEL_W / 2, 0), axis="Y", seg=32) \
        .cyl(WHEEL_R * 0.3, 0.006, loc=(0, -WHEEL_W / 2, 0), axis="Y", seg=32) \
        .done()
    cable(name + "_motor_cable", m,
          [(0.06, 0, 0.135), (0.02, 0.03, 0.14), (-0.05, 0.02, 0.13)], 0.004)


def battery_pack(parent):
    bp = helper("battery_pack", parent, (0.0, 0, BASE_Z0 + 0.08))
    Part("battery_case", MAT["shell_metal"], bp, coll="Shell") \
        .box((0.30, 0.28, 0.004), loc=(0, 0, -0.056)) \
        .box((0.30, 0.004, 0.11), loc=(0, 0.14, 0)) \
        .box((0.30, 0.004, 0.11), loc=(0, -0.14, 0)) \
        .box((0.004, 0.28, 0.11), loc=(0.15, 0, 0)) \
        .box((0.004, 0.28, 0.11), loc=(-0.15, 0, 0)).done()
    # 18650 电芯阵列 14 x 13（阵列修改器，节距 = 直径 x 1.03）
    nx, ny, r, h = 14, 13, 0.0092, 0.065
    pitch = 2 * r * 1.03
    x0, y0 = -(nx - 1) * pitch / 2, -(ny - 1) * pitch / 2
    cell = Part("battery_cells", MAT["cell"], bp, coll="Electronics") \
        .cyl(r, h, loc=(x0, y0, -0.018), seg=12) \
        .cyl(r * 0.45, 0.003, loc=(x0, y0, 0.016), seg=8).done(qty=nx * ny)
    a1 = cell.modifiers.new("ArrayX", "ARRAY")
    a1.count, a1.relative_offset_displace = nx, (1.03, 0, 0)
    a2 = cell.modifiers.new("ArrayY", "ARRAY")
    a2.count, a2.relative_offset_displace = ny, (0, 1.03, 0)
    ni = Part("battery_nickel", MAT["nickel"], bp, coll="Electronics")
    for j in range(ny):
        ni.box((nx * pitch, 0.006, 0.0008), loc=(0, y0 + j * pitch, 0.0165))
    ni.done(qty=ny)
    # BMS 板
    Part("battery_bms_pcb", MAT["pcb"], bp, coll="Electronics") \
        .box((0.22, 0.12, 0.003), loc=(0, 0, 0.035)).done()
    bc = Part("battery_bms_chips", MAT["chip"], bp, coll="Electronics")
    for i in range(6):
        bc.box((0.02, 0.014, 0.004), loc=(-0.08 + i * 0.032, 0.03, 0.038))
    for i in range(4):
        bc.box((0.012, 0.012, 0.008), loc=(-0.06 + i * 0.04, -0.03, 0.04))
    bc.done()
    # R4：箱盖 + 螺钉、主保险、SB120 快插、提手
    Part("battery_lid", MAT["alu_dark"], bp, coll="Structure") \
        .rbox((0.304, 0.284, 0.003), 0.01, loc=(0, 0, 0.0565)).done(
            spec="电池箱盖 5052 钣金 2 mm")
    screws("battery_lid_screws", bp,
           [(sx * 0.14, sy * 0.13, 0.058) for sx in (-1, 0, 1) for sy in (-1, 1)],
           "Z", 0.003)
    Part("battery_fuse", MAT["red"], bp, coll="Electronics") \
        .box((0.04, 0.016, 0.014), loc=(0.11, 0.06, 0.042)).done(
            spec="主保险 ANL 150 A")
    Part("battery_connector", MAT["orange"], bp, coll="Electronics") \
        .box((0.018, 0.04, 0.03), loc=(0.162, 0, 0.02)).done(bevel=0.002,
                                                              spec="SB120 快插 灰")
    Part("battery_handle", MAT["black"], bp, coll="Structure") \
        .box((0.012, 0.012, 0.014), loc=(-0.06, 0, 0.065)) \
        .box((0.012, 0.012, 0.014), loc=(0.06, 0, 0.065)) \
        .box((0.132, 0.014, 0.008), loc=(0, 0, 0.076)).done(bevel=0.003)
    cable("battery_pos", bp, [(0.171, 0.01, 0.02), (0.2, 0.03, 0.05),
                              (0.21, 0.05, 0.1)], 0.005, "cable_red")
    cable("battery_neg", bp, [(0.171, -0.01, 0.02), (0.2, -0.03, 0.05),
                              (0.21, -0.05, 0.1)], 0.005)


def base(root):
    b = helper("base", root, (0, 0, 0))
    L, W = BASE_L, BASE_W
    z0, zt = BASE_Z0, DECK_TOP
    # 铝型材框架（20x20 型材 + 槽）
    fr = Part("base_frame", MAT["alu"], b, coll="Structure")
    s = 0.02
    # 上层：完整矩形框
    zz = zt - s / 2
    for yy in (-W / 2 + s, W / 2 - s):
        fr.box((L - 0.04, s, s), loc=(0, yy, zz))
    for xx in (-L / 2 + s, 0.0, L / 2 - s):
        fr.box((s, W - 0.04, s), loc=(xx, 0, zz))
    # 下层：只在两对舵轮之间（R4：避让舵轮 360° 转向扫掠空间）
    zz = z0 + s / 2
    if VARIANT["base"] == "diff":
        # R41：差速驱动轮在 x=0、|y|=W/2−0.075：去掉侧梁与 x=0 横梁，横梁收到 |y|≤W/2−0.12
        wi = W - 0.24
        for xx in (-0.10, 0.10):
            fr.box((s, wi, s), loc=(xx, 0, zz))
        for yy in (-wi / 2 + s / 2, wi / 2 - s / 2):
            fr.box((0.2 - s, s, s), loc=(0, yy, zz))
        for xx in (-0.14, 0.14):              # 立柱保持在侧边（轮子前后 ≥ 0.05）
            for yy in (-W / 2 + s, W / 2 - s):
                fr.box((s, s, BASE_H), loc=(xx, yy, (z0 + zt) / 2))
    else:
        for yy in (-W / 2 + s, W / 2 - s):
            fr.box((0.28, s, s), loc=(0, yy, zz))
        for xx in (-0.14, 0.0, 0.14):
            fr.box((s, W - 0.04, s), loc=(xx, 0, zz))
        for xx in (-0.14, 0.14):
            for yy in (-W / 2 + s, W / 2 - s):
                fr.box((s, s, BASE_H), loc=(xx, yy, (z0 + zt) / 2))
    for xx in (-L / 2 + s, L / 2 - s):
        for yy in (-W / 2 + s, W / 2 - s):
            fr.box((s, s, BASE_H), loc=(xx, yy, (z0 + zt) / 2))
    fr.done(bevel=0.002)
    bw = (W - 0.24) if VARIANT["base"] == "diff" else (W - 0.02)   # 差速：给驱动轮让位
    Part("base_bottom_plate", MAT["alu_dark"], b, coll="Structure") \
        .box((L - 0.4, bw, 0.006), loc=(0, 0, z0 - 0.003)).done()
    Part("base_top_deck", MAT["alu"], b, coll="Structure") \
        .box((L - 0.02, W - 0.02, 0.008), loc=(0, 0, zt + 0.004)).done(bevel=0.002)
    # 外壳：圆角薄壁注塑围板 + 顶盖（R2）
    so_x, so_y = L / 2 + 0.021, W / 2 + 0.021       # 外表面
    zc = (z0 + zt) / 2
    Part("base_shell_skirt", MAT["shell"], b, coll="Shell") \
        .rtube((2 * so_x, 2 * so_y, BASE_H + 0.02), 0.06, 0.004, loc=(0, 0, zc)) \
        .done()
    Part("base_shell_top", MAT["shell"], b, coll="Shell") \
        .rbox((2 * so_x, 2 * so_y, 0.008), 0.06, loc=(0, 0, zt + 0.018)) \
        .done(bevel=0.003)
    # 分型线（围板上下分体）
    Part("base_parting_line", MAT["chip"], b, coll="Shell") \
        .rtube((2 * so_x + 0.001, 2 * so_y + 0.001, 0.0015), 0.0605, 0.0015,
               loc=(0, 0, zt - 0.045)).done()
    # 侧面通风格栅（左右各 8 条）
    vent = Part("base_side_vents", MAT["chip"], b, coll="Shell")
    for sy in (-1, 1):
        for i in range(8):
            vent.box((0.008, 0.0012, 0.07),
                     loc=(-0.26 + i * 0.016, sy * (so_y + 0.0004), z0 + 0.17))
    vent.done(qty=16)
    # 顶盖紧固螺钉
    screws("base_top_screws", b,
           [(sx * (so_x - 0.03), sy * (so_y - 0.09), zt + 0.022)
            for sx in (-1, 1) for sy in (-1, 1)] +
           [(sx * 0.12, sy * (so_y - 0.02), zt + 0.022)
            for sx in (-1, 1) for sy in (-1, 1)], "Z", 0.004)
    # 后部服务面板：电源开关、充电口、RJ45、USB-C、状态灯、铭牌
    px, pz = -so_x - 0.002, z0 + 0.2
    Part("service_panel", MAT["alu_dark"], b, coll="Structure") \
        .rbox((0.08, 0.24, 0.004), 0.008, loc=(px, 0, pz),
              rot=(0, 90, 0)).done(bevel=0.001)
    Part("power_switch", MAT["red"], b, coll="Electronics") \
        .ring(0.009, 0.013, 0.006, loc=(px - 0.004, -0.085, pz), axis="-X") \
        .cyl(0.008, 0.008, loc=(px - 0.005, -0.085, pz), axis="-X").done(
            spec="带灯自锁电源开关 φ22")
    Part("charge_port", MAT["black"], b, coll="Electronics") \
        .cyl(0.013, 0.012, loc=(px - 0.006, -0.045, pz), axis="-X", seg=24) \
        .done(spec="充电插座 XT90 / 60 A")
    Part("charge_port_pins", MAT["copper"], b, coll="Electronics") \
        .cyl(0.003, 0.004, loc=(px - 0.013, -0.05, pz), axis="-X", seg=10) \
        .cyl(0.003, 0.004, loc=(px - 0.013, -0.04, pz), axis="-X", seg=10) \
        .done(qty=2)
    Part("rj45_port", MAT["steel"], b, coll="Electronics") \
        .box((0.008, 0.016, 0.014), loc=(px - 0.004, -0.005, pz)).done(
            spec="RJ45 千兆 带屏蔽")
    Part("usbc_port", MAT["steel"], b, coll="Electronics") \
        .rbox((0.0035, 0.009, 0.006), 0.0015, loc=(px - 0.003, 0.02, pz),
              rot=(0, 90, 0)).done(spec="USB-C 调试口")
    Part("service_status_led", MAT["led_green"], b, coll="Sensors") \
        .cyl(0.003, 0.003, loc=(px - 0.003, 0.04, pz), axis="-X", seg=12).done()
    label("nameplate", b, "WDH-1  48V 2.3kWh\nSN WDH1-000001",
          (px - 0.0026, 0.07, pz), face="-X", size=0.008, mat="nickel",
          spec="铭牌 激光打标")
    # 前脸 Logo
    label("front_logo", b, "WDH-1", (so_x + 0.0006, 0.16, zt - 0.075), face="+X",
          size=0.03, mat="alu_dark", depth=0.0006, spec="Logo 丝印")

    # 驱动：四舵轮（默认）/ 差速 / 麦轮（R41–R42）
    if not family.build_base_drive(globals_ns(), b):
        for nm, sx, sy in (("FL", 1, 1), ("FR", 1, -1), ("RL", -1, 1), ("RR", -1, -1)):
            swerve_module("swerve_" + nm, b, sx * (L / 2 - 0.11), sy * (W / 2 - 0.1))

    battery_pack(b)

    # 配电与控制
    ez = z0 + 0.19
    Part("pdu_board", MAT["pcb"], b, coll="Electronics") \
        .box((0.16, 0.12, 0.003), loc=(0.12, 0.0, ez)).done()
    pd = Part("pdu_parts", MAT["chip"], b, coll="Electronics")
    for i in range(5):
        pd.box((0.018, 0.012, 0.012), loc=(0.07 + i * 0.025, 0.035, ez + 0.008))
    pd.done()
    Part("pdu_fuses", MAT["red"], b, coll="Electronics") \
        .box((0.1, 0.012, 0.01), loc=(0.12, -0.03, ez + 0.006)).done()
    dcdc = Part("dcdc_module", MAT["alu_dark"], b, coll="Electronics") \
        .box((0.09, 0.06, 0.03), loc=(0.12, 0.17, ez)).done(bevel=0.002)
    fins = Part("dcdc_fins", MAT["alu"], b, coll="Electronics") \
        .box((0.09, 0.002, 0.012), loc=(0.12, 0.145, ez + 0.021)).done(qty=10)
    fa = fins.modifiers.new("Array", "ARRAY")
    fa.count, fa.use_relative_offset = 10, False
    fa.use_constant_offset, fa.constant_offset_displace = True, (0, 0.0055, 0)
    Part("main_contactor", MAT["black"], b, coll="Electronics") \
        .box((0.05, 0.05, 0.06), loc=(0.12, -0.16, ez + 0.02)) \
        .cyl(0.006, 0.012, loc=(0.11, -0.16, ez + 0.056)) \
        .cyl(0.006, 0.012, loc=(0.13, -0.16, ez + 0.056)).done(bevel=0.003)
    Part("chassis_controller", MAT["alu_dark"], b, coll="Electronics") \
        .box((0.1, 0.1, 0.035), loc=(-0.2, 0.0, ez + 0.06)).done(bevel=0.003)
    Part("chassis_controller_pcb", MAT["pcb"], b, coll="Electronics") \
        .box((0.09, 0.09, 0.002), loc=(-0.2, 0.0, ez + 0.08)).done()
    # 风扇 y=±80 mm：避让后舵轮零位感应块的 360° 转向扫掠圆（R70，中心 y=±190）
    for i, yy in enumerate((0.08, -0.08)):
        Part(f"base_fan_{i}", MAT["black"], b, coll="Electronics") \
            .ring(0.03, 0.036, 0.015, loc=(-L / 2 + 0.035, yy, ez), axis="X") \
            .cyl(0.012, 0.015, loc=(-L / 2 + 0.035, yy, ez), axis="X").done()
        bl = Part(f"base_fan_blades_{i}", MAT["black"], b, coll="Electronics")
        for fx, fy, a in radial(7, 0.02):
            bl.box((0.002, 0.016, 0.01), loc=(-L / 2 + 0.035, yy + fy, ez + fx),
                   rot=(90 - a, 0, 0))
        bl.done()

    # R4：顶盖密封条 + 顶升支撑垫
    Part("base_top_seal", MAT["rubber"], b, coll="Structure") \
        .rtube((2 * so_x - 0.002, 2 * so_y - 0.002, 0.004), 0.059, 0.003,
               loc=(0, 0, zt + 0.012)).done(spec="EPDM 密封条 IP54")
    Part("base_jack_pads", MAT["rubber"], b, coll="Structure") \
        .cyl(0.015, 0.01, loc=(L / 2 - 0.03, W / 2 - 0.03, z0 - 0.011)) \
        .cyl(0.015, 0.01, loc=(L / 2 - 0.03, -W / 2 + 0.03, z0 - 0.011)) \
        .cyl(0.015, 0.01, loc=(-L / 2 + 0.03, W / 2 - 0.03, z0 - 0.011)) \
        .cyl(0.015, 0.01, loc=(-L / 2 + 0.03, -W / 2 + 0.03, z0 - 0.011)) \
        .done(qty=4, spec="顶升/运输支撑垫")

    # 传感器：对角两颗安全激光扫描仪（内移避开顶盖圆角）
    for i, (xx, yy) in enumerate(((L / 2 - 0.035, W / 2 - 0.035),
                                  (-L / 2 + 0.035, -W / 2 + 0.035))):
        Part(f"lidar_{i}_body", MAT["black"], b, coll="Sensors") \
            .cyl(0.035, 0.04, loc=(xx, yy, zt + 0.045), seg=40) \
            .cyl(0.032, 0.015, loc=(xx, yy, zt + 0.075), seg=40).done(
                bevel=0.002, spec="安全激光扫描仪 PL d / 270° / 5.5 m 保护场")
        Part(f"lidar_{i}_window", MAT["glass"], b, coll="Sensors") \
            .cyl(0.034, 0.02, loc=(xx, yy, zt + 0.058), seg=40).done()
    # 前向深度相机
    Part("base_depth_cam", MAT["black"], b, coll="Sensors") \
        .box((0.025, 0.09, 0.025), loc=(L / 2 + 0.01, 0, z0 + 0.15)).done(bevel=0.003)
    lens = Part("base_depth_lens", MAT["glass"], b, coll="Sensors")
    for yy in (-0.03, 0.0, 0.03):
        lens.cyl(0.007, 0.004, loc=(L / 2 + 0.024, yy, z0 + 0.15), axis="X", seg=20)
    lens.done()
    # 超声波阵列
    us = Part("ultrasonic_array", MAT["steel"], b, coll="Sensors")
    for yy in (-0.18, -0.06, 0.06, 0.18):
        us.cyl(0.011, 0.01, loc=(L / 2 + 0.024, yy, z0 + 0.09), axis="X", seg=20)
        us.cyl(0.011, 0.01, loc=(-L / 2 - 0.024, yy, z0 + 0.09), axis="X", seg=20)
    us.done()
    # 防撞条
    Part("bumper", MAT["rubber"], b, coll="Structure") \
        .box((0.03, W + 0.05, 0.03), loc=(L / 2 + 0.035, 0, z0 + 0.03)) \
        .box((0.03, W + 0.05, 0.03), loc=(-L / 2 - 0.035, 0, z0 + 0.03)) \
        .done(bevel=0.008, qty=2, spec="安全触边 PL d")
    # 急停 + 灯带 + 充电触点
    Part("estop_base", MAT["yellow"], b, coll="Structure") \
        .cyl(0.028, 0.02, loc=(-L / 2 + 0.06, W / 2 - 0.06, zt + 0.03)).done()
    Part("estop_button", MAT["red"], b, coll="Structure") \
        .cyl(0.02, 0.02, loc=(-L / 2 + 0.06, W / 2 - 0.06, zt + 0.05)) \
        .sph(0.02, loc=(-L / 2 + 0.06, W / 2 - 0.06, zt + 0.06),
             scale=(1, 1, 0.4)).done(smooth=True)
    Part("base_light_strip", MAT["led_blue"], b, coll="Sensors") \
        .box((L + 0.035, 0.004, 0.008), loc=(0, W / 2 + 0.022, zt - 0.02)) \
        .box((L + 0.035, 0.004, 0.008), loc=(0, -W / 2 - 0.022, zt - 0.02)) \
        .box((0.004, W + 0.035, 0.008), loc=(L / 2 + 0.022, 0, zt - 0.02)).done()
    Part("charge_contacts", MAT["copper"], b, coll="Electronics") \
        .box((0.006, 0.05, 0.02), loc=(-L / 2 - 0.022, 0.04, z0 + 0.1)) \
        .box((0.006, 0.05, 0.02), loc=(-L / 2 - 0.022, -0.04, z0 + 0.1)).done(
            qty=2, spec="自动回充触点 镀金铜排")
    # 主干线缆
    # 主干线缆汇入立柱底部过线护套
    gx = COL_X + 0.04
    Part("lift_grommet", MAT["rubber"], b, coll="Structure") \
        .ring(0.01, 0.02, 0.012, loc=(gx, 0.0, zt + 0.004), seg=24).done(
            spec="过线护套 φ20")
    cable("base_bus_power", b, [(0.18, 0.05, ez + 0.02), (0.05, 0.08, zt - 0.03),
                                (gx + 0.01, 0.01, zt - 0.03),
                                (gx, 0.004, zt + 0.02)], 0.006, "cable_red")
    cable("base_bus_can", b, [(-0.2, 0.05, ez + 0.08), (-0.1, 0.02, zt - 0.03),
                              (gx - 0.01, -0.004, zt - 0.02),
                              (gx, -0.004, zt + 0.02)], 0.003, "cable_orange")
    return b


# ---------------------------------------------------------------------------
# 升降立柱（伸缩式：外柱固定，内桅杆 + 滑台随 lift 关节移动）
# ---------------------------------------------------------------------------
COL_X, COL_Z0, COL_H = -0.04, DECK_TOP + 0.01, 0.46
LIFT_ZERO = 0.20        # 滑台零位高度（立柱坐标）；行程 −0.09 ~ +0.16
MAST_TOP_OFF = 0.37     # 滑台到桅杆顶板的距离（最低位时顶板高出外罩 14 mm）
COVER_W, COVER_D = 0.168, 0.196   # 立柱外罩外形 (X, Y)


def lift(base_obj):
    c = helper("lift_column", base_obj, (COL_X, 0, COL_Z0))
    H = COL_H
    Part("lift_base_flange", MAT["alu_dark"], c, coll="Structure") \
        .box((0.2, 0.22, 0.012), loc=(0, 0, 0.006)).done(bevel=0.002)
    Part("lift_backplate", MAT["alu"], c, coll="Structure") \
        .box((0.012, 0.16, H), loc=(-0.07, 0, H / 2)).done(bevel=0.002)
    rails = Part("lift_rails", MAT["steel"], c, coll="Structure")
    for y in (-0.055, 0.055):
        rails.box((0.012, 0.015, H - 0.02), loc=(-0.058, y, H / 2))
    rails.done(bevel=0.001)
    # 滚珠丝杠 + 螺纹 + 轴承座
    Part("lift_ballscrew", MAT["steel"], c, coll="Actuators") \
        .cyl(0.008, H - 0.06, loc=(-0.035, 0, H / 2), seg=20).done()
    helix("lift_ballscrew_thread", c, (-0.035, 0), 0.0085, 0.04, H - 0.04, 80,
          0.0012, "steel", coll="Actuators", ppt=10)
    bh = Part("lift_bearing_blocks", MAT["alu_dark"], c, coll="Actuators")
    for z in (0.035, H - 0.02):
        bh.box((0.035, 0.04, 0.02), loc=(-0.045, 0, z))
    bh.done(bevel=0.002)
    # 底部伺服电机 + 联轴器（电机倒置在甲板下方）
    Part("lift_motor", MAT["alu_dark"], c, coll="Actuators") \
        .box((0.045, 0.045, 0.08), loc=(-0.035, 0, -0.05)) \
        .cyl(0.012, 0.012, loc=(-0.035, 0, -0.095)).done(bevel=0.003)
    Part("lift_coupling", MAT["alu"], c, coll="Actuators") \
        .cyl(0.011, 0.025, loc=(-0.035, 0, 0.0125), seg=20).done()
    # 外罩：圆角薄壁注塑件 + 罩口防尘刮条（R4）
    Part("lift_cover", MAT["shell"], c, coll="Shell") \
        .rtube((COVER_W, COVER_D, H), 0.02, 0.004, loc=(0, 0, H / 2)).done()
    Part("lift_wiper", MAT["rubber"], c, coll="Structure") \
        .rtube((COVER_W + 0.004, COVER_D + 0.004, 0.006), 0.022, 0.004,
               loc=(0, 0, H - 0.003)).done(spec="防尘刮条 TPU")

    # 滑台（lift 关节）
    zc = LIFT_ZERO + POSE["lift"]
    car = joint("lift", c, (0, 0, zc), size=0.06, key="lift", axis="Z", kind="loc")
    car["wdh_zero"] = LIFT_ZERO          # 升降零位（URDF/限位基准）
    # 夹手警示标签（外罩正面，低于随动护罩最低位）
    wx = COVER_W / 2
    Part("lift_warning_plate", MAT["yellow"], c, coll="Labels") \
        .rbox((0.03, 0.12, 0.001), 0.004, loc=(wx + 0.0005, 0, 0.12),
              rot=(0, 90, 0)).done(spec="警示标签 ISO 7010 W024")
    label("lift_warning_text", c, "CAUTION  PINCH POINT", (wx + 0.0012, 0, 0.12),
          face="+X", size=0.009, mat="black", depth=0.0002)
    # 滑台、滑块、丝杠螺母与导轨/丝杠为设计配合面（iface: lift）
    iface(Part("lift_carriage", MAT["alu"], car, coll="Structure")
          .box((0.03, 0.15, 0.1), loc=(-0.035, 0, 0))
          .box((0.05, 0.12, 0.012), loc=(0.005, 0, -0.006)).done(bevel=0.002), "lift")
    sb = Part("lift_slide_blocks", MAT["steel_dark"], car, coll="Structure")
    for y in (-0.055, 0.055):
        for z in (-0.03, 0.03):
            sb.box((0.012, 0.028, 0.03), loc=(-0.05, y, z))
    iface(sb.done(bevel=0.001, qty=4, spec="MGN15H 滑块"), "lift")
    iface(Part("lift_screw_nut", MAT["copper"], car, coll="Actuators")
          .cyl(0.016, 0.03, loc=(-0.035, 0, 0), seg=24).done(
              spec="滚珠丝杠螺母 SFU1605"), "lift")
    # 内桅杆（方管）+ 顶板
    mast = Part("lift_mast", MAT["alu"], car, coll="Structure")
    for y in (-0.05, 0.05):
        mast.box((0.02, 0.02, MAST_TOP_OFF), loc=(0.02, y, MAST_TOP_OFF / 2))
    mast.box((0.02, 0.1, 0.02), loc=(0.02, 0, 0.12))
    mast.done(bevel=0.002)
    Part("lift_top_plate", MAT["alu_dark"], car, coll="Structure") \
        .rbox((COVER_W + 0.014, COVER_D + 0.014, 0.012), 0.024,
              loc=(0, 0, MAST_TOP_OFF)).done(bevel=0.002)
    # 随动护罩：挂在顶板下，套在外罩外侧，最高位时仍与外罩重叠 ≥20 mm（R4）
    sl = MAST_TOP_OFF - 0.006 - (H - (LIFT_ZERO + 0.16)) + 0.02
    Part("lift_sleeve", MAT["shell"], car, coll="Shell") \
        .rtube((COVER_W + 0.012, COVER_D + 0.012, sl), 0.024, 0.003,
               loc=(0, 0, MAST_TOP_OFF - 0.006 - sl / 2)).done(
            spec="随动护罩 PC/ABS")
    # 拖链（阵列修改器，立柱中线前侧）
    cz0 = 0.03
    ch = Part("lift_drag_chain", MAT["black"], c, coll="Cables") \
        .box((0.018, 0.03, 0.014), loc=(0.05, 0, cz0)).done(bevel=0.002)
    ca = ch.modifiers.new("Array", "ARRAY")
    ca.count = max(1, int((zc - 0.05 - cz0) / 0.0154))
    ca.relative_offset_displace = (0, 0, 1.1)
    ch["wdh_qty"] = ca.count
    ch["wdh_spec"] = "塑料拖链 15x30 链节"
    cable("lift_cable_bundle", c, [(0.05, 0.0, 0.0), (0.05, 0.0, zc * 0.5),
                                   (0.05, 0.0, zc - 0.03)], 0.006)
    cable("lift_cable_mast", car, [(0.05, 0.0, -0.03), (0.045, 0.02, 0.15),
                                   (0.03, 0.0, MAST_TOP_OFF - 0.01)], 0.006)
    return car


# ---------------------------------------------------------------------------
# 腰部 + 躯干
# ---------------------------------------------------------------------------
TORSO_H, TORSO_W, TORSO_D = 0.46, 0.34, 0.2
SHOULDER_Z, SHOULDER_Y = 0.40, 0.19


def torso(car):
    top = helper("waist_mount", car, (0.0, 0, MAST_TOP_OFF + 0.006))
    # 腰偏航 WJ-130
    actuator("waist_yaw_act", top, "WJ-130", loc=(0, 0, 0.0425), axis="Z",
             drives="waist_yaw")
    wy = joint("waist_yaw", top, (0, 0, 0.085), (0, 0, POSE["waist_yaw"]), 0.08,
               key="waist_yaw", axis="Z")
    # 俯仰支架 U 型夹（坐在偏航输出法兰上）
    br = Part("waist_bracket", MAT["alu"], wy, coll="Structure")
    br.box((0.14, 0.2, 0.014), loc=(0, 0, 0.007))
    for s in (-1, 1):
        br.box((0.1, 0.014, 0.1), loc=(0, s * 0.093, 0.06))
    iface(br.done(bevel=0.003), ["waist_yaw", "waist_pitch"])
    # 腰俯仰 WJ-130（输出朝 +Y），+Y 侧为惰轮轴承
    actuator("waist_pitch_act", wy, "WJ-130", loc=(0, -0.04, 0.08), axis="Y",
             drives="waist_pitch")
    iface(Part("waist_pitch_bearing", MAT["steel"], wy, coll="Actuators")
          .ring(0.02, 0.035, 0.014, loc=(0, 0.093, 0.08), axis="Y")
          .done(spec="深沟球轴承 6004"), "waist_pitch")
    # 防尘波纹管（柔性件）
    bel = Part("waist_bellows", MAT["bellows"], wy, coll="Shell")
    for i in range(9):   # 首节在支架底板角部（R122 mm）上方，末节距腹部下沿 8 mm
        bel.torus(0.125, 0.008, loc=(0, 0, 0.03 + i * 0.018), seg=48, seg2=8)
    flex(bel.done(smooth=True, spec="EPDM 波纹管 φ250"))

    wp = joint("waist_pitch", wy, (0, 0, 0.08), (0, POSE["waist_pitch"], 0), 0.08,
               key="waist_pitch", axis="Y")
    # 俯仰输出：输出盘 + 双侧连杆 + 惰轮侧轴 + 垫片（R4），躯干底板距轴 90 mm
    TZ = 0.09
    out = Part("waist_pitch_output", MAT["alu"], wp, coll="Structure")
    out.cyl(0.045, 0.01, loc=(0, 0.0075, 0), axis="Y", seg=40)
    out.box((0.07, 0.01, TZ), loc=(0, 0.0075, TZ / 2))
    out.box((0.07, 0.01, TZ), loc=(0, 0.075, TZ / 2))
    out.cyl(0.03, 0.01, loc=(0, 0.075, 0), axis="Y", seg=32)
    out.box((0.08, 0.09, 0.004), loc=(0, 0.04, TZ - 0.002))
    iface(out.done(bevel=0.002), "waist_pitch")
    iface(Part("waist_idler_shaft", MAT["steel"], wp, coll="Actuators")
          .cyl(0.02, 0.022, loc=(0, 0.091, 0), axis="Y", seg=24).done(), "waist_pitch")
    t = helper("torso", wp, (0, 0, TZ))
    # 骨架：脊柱 + 三层隔板 + 肩梁
    fr = Part("torso_frame", MAT["alu"], t, coll="Structure")
    fr.box((0.12, 0.17, 0.012), loc=(0, 0, 0.006))
    fr.box((0.015, 0.12, TORSO_H - 0.05), loc=(-0.07, 0, TORSO_H / 2))
    for z in (0.12, 0.25):
        fr.box((0.15, TORSO_W - 0.06, 0.006), loc=(0, 0, z))
    fr.box((0.08, 2 * SHOULDER_Y - 0.05, 0.04), loc=(0, 0, SHOULDER_Z))
    fr.box((0.12, 0.08, 0.012), loc=(0, 0, TORSO_H - 0.02))
    fr.done(bevel=0.003)
    Part("torso_frame_holes", MAT["alu_dark"], t, coll="Structure") \
        .cyl(0.02, 0.018, loc=(-0.07, 0, 0.18), axis="X") \
        .cyl(0.02, 0.018, loc=(-0.07, 0, 0.30), axis="X").done()
    # 外壳：胸腔（缩放圆柱）+ 腹部 + 背板
    Part("torso_shell", MAT["shell"], t, coll="Shell") \
        .cyl(0.5, 1.0, loc=(0.0, 0, 0.3), seg=48,
             scale=(TORSO_D, TORSO_W, 0.3)) \
        .cone(0.5, 0.5, 1.0, loc=(0.0, 0, 0.09), seg=48,
              scale=(TORSO_D * 0.82, TORSO_W * 0.62, 0.14)) \
        .done(smooth=True)
    Part("chest_plate", MAT["alu_dark"], t, coll="Shell") \
        .box((0.01, 0.2, 0.12), loc=(TORSO_D / 2 + 0.002, 0, 0.3)).done(bevel=0.004)
    # R2：背部检修盖板 + 螺钉、侧面分型线、肩部通风
    bx = -TORSO_D / 2 - 0.002
    Part("torso_service_cover", MAT["shell"], t, coll="Shell") \
        .rbox((0.2, 0.1, 0.004), 0.012, loc=(bx, 0, 0.3), rot=(0, 90, 0)) \
        .done(bevel=0.001, spec="检修盖板 PC/ABS 快拆")
    screws("torso_cover_screws", t,
           [(bx - 0.002, sy * 0.04, 0.3 + sz * 0.088)
            for sy in (-1, 1) for sz in (-1, 1)], "-X", 0.003)
    label("torso_back_label", t, "SERVICE", (bx - 0.0021, 0, 0.36),
          face="-X", size=0.012, mat="alu_dark", depth=0.0002)
    # 前后壳分型线（水平环）
    Part("torso_parting_line", MAT["chip"], t, coll="Shell") \
        .ring(0.5, 0.506, 0.0015, loc=(0, 0, 0.2), seg=48,
              scale=(TORSO_D, TORSO_W, 1)).done()
    # 顶部通风槽（左右各 5 条）
    tv = Part("torso_top_vents", MAT["chip"], t, coll="Shell")
    for sy in (-1, 1):
        for i in range(5):
            tv.box((0.05, 0.004, 0.0012), loc=(0.0, sy * (0.05 + i * 0.012), 0.4505))
    tv.done(qty=10)
    Part("chest_light", MAT["led_blue"], t, coll="Sensors") \
        .box((0.004, 0.16, 0.006), loc=(TORSO_D / 2 + 0.008, 0, 0.23)).done()
    # 胸部 RGB-D 相机
    Part("chest_cam", MAT["black"], t, coll="Sensors") \
        .box((0.025, 0.1, 0.028), loc=(TORSO_D / 2 + 0.01, 0, 0.36)).done(bevel=0.004)
    lens = Part("chest_cam_lens", MAT["glass"], t, coll="Sensors")
    for y in (-0.035, -0.012, 0.012, 0.035):
        lens.cyl(0.006, 0.004, loc=(TORSO_D / 2 + 0.024, y, 0.36), axis="X", seg=20)
    lens.done()

    # 主控计算模组 + 散热鳍片 + 风扇
    Part("compute_module", MAT["alu_dark"], t, coll="Electronics") \
        .box((0.1, 0.16, 0.03), loc=(0.0, 0, 0.145)).done(bevel=0.002)
    Part("compute_pcb", MAT["pcb"], t, coll="Electronics") \
        .box((0.09, 0.15, 0.002), loc=(0.0, 0, 0.162)).done()
    Part("compute_soc", MAT["chip"], t, coll="Electronics") \
        .box((0.04, 0.04, 0.004), loc=(0.0, 0.02, 0.165)) \
        .box((0.012, 0.02, 0.003), loc=(0.03, -0.04, 0.165)) \
        .box((0.012, 0.02, 0.003), loc=(0.03, -0.015, 0.165)).done()
    fins = Part("compute_fins", MAT["alu"], t, coll="Electronics") \
        .box((0.09, 0.0015, 0.025), loc=(0.0, -0.07, 0.18)).done(qty=24)
    fa = fins.modifiers.new("Array", "ARRAY")
    fa.count, fa.use_relative_offset = 24, False
    fa.use_constant_offset, fa.constant_offset_displace = True, (0, 0.006, 0)
    Part("compute_fan", MAT["black"], t, coll="Electronics") \
        .ring(0.028, 0.032, 0.012, loc=(0.0, 0, 0.2)) \
        .cyl(0.01, 0.012, loc=(0.0, 0, 0.2)).done()
    bl = Part("compute_fan_blades", MAT["black"], t, coll="Electronics")
    for x, y, a in radial(9, 0.018):
        bl.box((0.016, 0.003, 0.008), loc=(x, y, 0.2), rot=(25, 0, a))
    bl.done()
    # 双臂驱动板 + IMU + 5G 模块 + 天线 + 扬声器
    for s in (-1, 1):
        Part(f"arm_driver_board_{'L' if s > 0 else 'R'}", MAT["pcb"], t,
             coll="Electronics") \
            .box((0.12, 0.003, 0.09), loc=(0, s * 0.12, 0.33)).done()
        dc = Part(f"arm_driver_chips_{'L' if s > 0 else 'R'}", MAT["chip"], t,
                  coll="Electronics")
        for i in range(4):
            dc.box((0.016, 0.004, 0.016),
                   loc=(-0.04 + i * 0.027, s * 0.117, 0.33))
        dc.done()
        Part(f"speaker_{'L' if s > 0 else 'R'}", MAT["black"], t, coll="Electronics") \
            .cyl(0.02, 0.012, loc=(0.05, s * 0.1, 0.08), axis="X") \
            .done()
    Part("imu", MAT["chip"], t, coll="Sensors") \
        .box((0.025, 0.025, 0.008), loc=(0, 0, 0.26)).done(bevel=0.001)
    Part("net_5g_module", MAT["steel"], t, coll="Electronics") \
        .box((0.05, 0.04, 0.006), loc=(-0.03, 0.05, 0.26)).done()
    ant = Part("antennas", MAT["black"], t, coll="Electronics")
    for y in (-0.1, 0.1):
        ant.cyl(0.004, 0.08, loc=(-0.055, y, 0.35), seg=10)
    ant.done()
    for i, (y, m) in enumerate(((0.02, "cable_black"), (-0.02, "cable_orange"),
                                (0.0, "cable_red"))):
        # 从腰部下方（穿过波纹管）进入躯干
        cable(f"spine_cable_{i}", t, [(0.0, y - 0.03, -0.17), (-0.03, y - 0.03, -0.05),
                                      (-0.05, y, 0.1), (-0.04, y * 3, 0.25),
                                      (0.0, 0.1 + y, SHOULDER_Z - 0.03)],
              0.004, m)
        cable(f"spine_cable_r{i}", t, [(-0.04, y * 3, 0.25),
                                       (0.0, -0.1 + y, SHOULDER_Z - 0.03)],
              0.004, m)

    # R4：上身急停（背顶）+ 搬运把手（背部）
    ex, ey, ez_ = -0.055, -0.09, TORSO_H - 0.01
    Part("torso_estop_base", MAT["yellow"], t, coll="Structure") \
        .cyl(0.022, 0.016, loc=(ex, ey, ez_ + 0.008), seg=32).done()
    Part("torso_estop_button", MAT["red"], t, coll="Structure") \
        .cyl(0.016, 0.014, loc=(ex, ey, ez_ + 0.023), seg=32) \
        .sph(0.016, loc=(ex, ey, ez_ + 0.03), scale=(1, 1, 0.4)).done(
            smooth=True, spec="急停开关 IEC 60947-5-5 (上身)")
    hx = -TORSO_D / 2 + 0.004      # 把手座贴合 y=±65 mm 处的椭圆壳面
    Part("torso_handle", MAT["black"], t, coll="Structure") \
        .box((0.036, 0.016, 0.02), loc=(hx - 0.012, 0.065, 0.425)) \
        .box((0.036, 0.016, 0.02), loc=(hx - 0.012, -0.065, 0.425)) \
        .cyl(0.009, 0.146, loc=(hx - 0.03, 0, 0.425), axis="Y", seg=24) \
        .done(bevel=0.002, spec="搬运把手 PA66-GF30 包胶")
    return t


# ---------------------------------------------------------------------------
# 灵巧手（手指沿 -Z，掌心朝 -s*Y，即朝向身体中线）
# ---------------------------------------------------------------------------
def finger(name, parent, loc, s, lengths, width, curl, rot=(0, 0, 0)):
    base = helper(name + "_base", parent, loc, rot)
    p = base
    rounded = detail.enabled(DETAIL_SEL, "P0-1")   # R5：圆角指节 + 关节凸台
    for i, ln in enumerate(lengths):
        j = joint(f"{name}_j{i}", p, (0, 0, 0) if i == 0 else (0, 0, -lengths[i - 1]),
                  (-s * curl * (1.0 + 0.3 * i), 0, 0), 0.015)
        jn, nxt = f"{name}_j{i}", f"{name}_j{i + 1}"
        iface(Part(f"{name}_pin{i}", MAT["steel"], j, coll="Actuators")
              .cyl(width * 0.22, width * 1.1, axis="X", seg=12).done(), jn)
        if rounded:
            ph = Part(f"{name}_phalanx{i}", MAT["alu_dark"], j, coll="Structure") \
                .rbox((width, width * 0.8, ln * 0.82), width * 0.3, loc=(0, 0, -ln / 2)) \
                .cyl(width * 0.42, width * 0.9, axis="X", seg=20) \
                .done(spec="指节 7075-T6 CNC 圆角截面")
        else:
            ph = Part(f"{name}_phalanx{i}", MAT["alu_dark"], j, coll="Structure") \
                .box((width, width * 0.8, ln * 0.82), loc=(0, 0, -ln / 2)) \
                .done(bevel=width * 0.12)
        iface(ph, jn)
        iface(ph, nxt)
        Part(f"{name}_tendon{i}", MAT["steel"], j, coll="Cables") \
            .cyl(0.0008, ln * 0.9, loc=(0, s * width * 0.3, -ln / 2), seg=6).done()
        if i == len(lengths) - 1:
            Part(f"{name}_tip_pad", MAT["rubber"], j, coll="Sensors") \
                .sph(width * 0.5, loc=(0, -s * width * 0.2, -ln * 0.85),
                     scale=(1, 0.7, 1.2)).done(smooth=True)
        p = j


def hand(name, parent, s, j7name):
    # R4：ISO 9409-1-50-4-M6 工具快换法兰（J7 输出 → 力传感器），手整体下移 10 mm
    tf = Part(name + "_tool_flange", MAT["alu_dark"], parent, coll="Structure") \
        .cyl(0.025, 0.01, loc=(0, 0, -0.005), seg=40).done(
            bevel=0.001, spec="ISO 9409-1-50-4-M6 快换法兰")
    iface(tf, j7name)
    pins = Part(name + "_tool_pins", MAT["steel"], parent, coll="Structure") \
        .cyl(0.003, 0.008, loc=(0.02, 0, -0.006), seg=12).done(
            qty=1, spec="ISO 8734 φ6 定位销")
    iface(pins, j7name)
    screws(name + "_tool_screws", parent,
           [(x * 0.8, y * 0.8, -0.01) for x, y, _ in radial(4, 0.025, 45)],
           "-Z", 0.004)
    h = helper(name, parent, (0, 0, -0.01))
    # 六维力/力矩传感器：外环 + 内毂 + 十字梁 + 应变片
    Part(name + "_ft_ring", MAT["alu"], h, coll="Sensors") \
        .ring(0.026, 0.032, 0.02, loc=(0, 0, -0.01), seg=40).done()
    Part(name + "_ft_hub", MAT["alu"], h, coll="Sensors") \
        .cyl(0.01, 0.02, loc=(0, 0, -0.01), seg=24).done()
    beams = Part(name + "_ft_beams", MAT["steel"], h, coll="Sensors")
    gauges = Part(name + "_ft_gauges", MAT["copper"], h, coll="Sensors")
    for x, y, a in radial(4, 0.018):
        beams.box((0.018, 0.004, 0.006), loc=(x, y, -0.01), rot=(0, 0, a))
        gauges.box((0.006, 0.0045, 0.0025), loc=(x, y, -0.006), rot=(0, 0, a))
    beams.done()
    gauges.done()
    Part(name + "_ft_cover", MAT["shell_metal"], h, coll="Shell") \
        .cyl(0.034, 0.022, loc=(0, 0, -0.01), seg=40).done()
    # 腕部状态灯环（R2）
    Part(name + "_wrist_led_ring", MAT["led_blue"], h, coll="Sensors") \
        .ring(0.0342, 0.0352, 0.003, loc=(0, 0, -0.018), seg=48).done(
            spec="RGB 状态灯环")
    # 腕部相机（手背侧 +X）
    Part(name + "_wrist_cam", MAT["black"], h, coll="Sensors") \
        .box((0.018, 0.035, 0.02), loc=(0.042, 0, -0.03)).done(bevel=0.002)
    Part(name + "_wrist_cam_lens", MAT["glass"], h, coll="Sensors") \
        .cyl(0.006, 0.004, loc=(0.045, 0, -0.041), seg=20).done()

    # 手掌骨架 + 外壳
    Part(name + "_palm_frame", MAT["alu"], h, coll="Structure") \
        .box((0.08, 0.006, 0.095), loc=(0, s * 0.01, -0.075)) \
        .box((0.08, 0.03, 0.006), loc=(0, 0, -0.024)) \
        .box((0.08, 0.03, 0.006), loc=(0, 0, -0.12)).done(bevel=0.001)
    Part(name + "_palm_shell", MAT["shell"], h, coll="Shell") \
        .box((0.088, 0.036, 0.1), loc=(0, 0, -0.073)).done(bevel=0.008)
    Part(name + "_palm_pad", MAT["rubber"], h, coll="Sensors") \
        .box((0.07, 0.004, 0.07), loc=(0, -s * 0.019, -0.08)).done(bevel=0.002)
    # 5 路微型直线驱动器（电机 + 丝杠）
    act = Part(name + "_linear_actuators", MAT["steel_dark"], h, coll="Actuators")
    rod = Part(name + "_actuator_rods", MAT["steel"], h, coll="Actuators")
    for x in (-0.03, -0.01, 0.01, 0.03):
        act.cyl(0.0055, 0.05, loc=(x, -s * 0.004, -0.06), seg=14)
        rod.cyl(0.0018, 0.04, loc=(x, -s * 0.004, -0.1), seg=8)
    act.cyl(0.0055, 0.04, loc=(0.03, -s * 0.004, -0.045), rot=(0, 50, 0), seg=14)
    act.done()
    rod.done()
    Part(name + "_hand_pcb", MAT["pcb"], h, coll="Electronics") \
        .box((0.07, 0.002, 0.06), loc=(0, s * 0.006, -0.07)).done()
    Part(name + "_hand_chips", MAT["chip"], h, coll="Electronics") \
        .box((0.012, 0.002, 0.012), loc=(-0.015, s * 0.004, -0.06)) \
        .box((0.012, 0.002, 0.012), loc=(0.015, s * 0.004, -0.06)).done()

    c = POSE["finger_curl"]
    for i, x in enumerate((-0.03, -0.01, 0.01, 0.03)):
        ln = (0.042, 0.028, 0.022) if i in (1, 2) else (0.036, 0.025, 0.02)
        finger(f"{name}_finger{i}", h, (x, 0, -0.124), s, ln, 0.017, c)
    # 拇指：从手掌前侧伸出，朝前下方，向掌心弯曲
    tloc, trot = (0.045, -s * 0.01, -0.05), (s * 25, -45, 0)
    if detail.enabled(DETAIL_SEL, "P0-1"):
        # R5 P0-1：拇指旋转（对掌）关节，绕拇指长轴（安装座局部 Z）
        side = "L" if s > 0 else "R"
        tm = helper(f"{name}_thumb_mount", h, tloc, trot)
        tr = joint(f"{name}_thumb_rot", tm, (0, 0, 0),
                   (0, 0, POSE["thumb_rot_" + side]), 0.015,
                   key="thumb_rot_" + side, axis="Z")
        tr["wdh_coaxial"] = True     # 与拇指 j0 同原点，干涉检查按相邻处理
        finger(f"{name}_thumb", tr, (0, 0, 0), s,
               (0.035, 0.028, 0.022), 0.019, c * 1.2)
    else:
        finger(f"{name}_thumb", h, tloc, s,
               (0.035, 0.028, 0.022), 0.019, c * 1.2, rot=trot)
    return h


# ---------------------------------------------------------------------------
# 7 自由度手臂
# ---------------------------------------------------------------------------
def yoke(name, jname, parent_link, jloc, joint_obj, along, osgn, model, gap,
         drop, up, width, rear=None, t=0.008):
    """R4 闭环 U 型夹：
    - 两侧板夹住沿 along 轴的关节模组，侧板从轴线上方 up 延伸到下方 drop，底板在 z=-drop
    - 输出侧：转接盘连接模组输出法兰与侧板（随 joint_obj 转动）
    - 惰轮侧：固定销轴 + 轴承（固定在 parent_link，位于 jloc），侧板绕其转动
    rear 为惰轮侧支承面到轴心距离（默认为模组后盖面 L/2）。"""
    R, L = ACT_MODELS[model][:2]
    ai = "XY".index(along)
    ax_pos, ax_neg = (("X", "-X") if along == "X" else ("Y", "-Y"))
    oax = ax_pos if osgn > 0 else ax_neg

    def v(a, z=0.0):
        p = [0.0, 0.0, z]
        p[ai] = a
        return tuple(p)

    p = Part(name + "_clevis", MAT["alu"], joint_obj, coll="Structure")
    hz = up + drop
    for sgn in (-1, 1):
        sz = [width, width, hz]
        sz[ai] = t
        p.box(tuple(sz), loc=v(sgn * (gap / 2 + t / 2), (up - drop) / 2))
    bz = [width, width, t]
    bz[ai] = gap + 2 * t
    p.box(tuple(bz), loc=(0, 0, -drop))
    iface(p.done(bevel=0.002), jname)
    # 输出转接盘
    la = gap / 2 - L / 2
    iface(Part(name + "_adapter", MAT["alu_dark"], joint_obj, coll="Structure")
          .cyl(R * 0.72, la, loc=v(osgn * (L / 2 + la / 2)), axis=oax, seg=40)
          .done(bevel=0.0008), jname)
    # 惰轮侧销轴 + 轴承（固定侧）
    rear = L / 2 if rear is None else rear
    lp = gap / 2 + t - rear
    pf = helper(name + "_idler_frame", parent_link, jloc)
    iface(Part(name + "_idler_pin", MAT["steel"], pf, coll="Actuators")
          .cyl(R * 0.3, lp, loc=v(-osgn * (rear + lp / 2)), axis=oax, seg=20)
          .done(), jname)
    iface(Part(name + "_idler_bearing", MAT["steel_dark"], pf, coll="Actuators")
          .ring(R * 0.3, R * 0.5, t, loc=v(-osgn * (gap / 2 + t / 2)), axis=oax, seg=24)
          .done(spec="深沟球轴承 61805"), jname)
    # R5：记录 U 型夹参数，供 P1-1 紧固件 / P1-2 挡圈使用
    YOKES.append(dict(name=name, jname=jname, joint=joint_obj, pf=pf, along=along,
                      osgn=osgn, gap=gap, t=t, R=R, L=L, up=up, drop=drop,
                      width=width))


YOKES = []   # R5：yoke() 参数记录


# 手臂关节型号分配（R4 系列化）
ARM_MODELS = ("WJ-100", "WJ-100", "WJ-80", "WJ-80", "WJ-60", "WJ-60", "WJ-50")
UPPER_ARM, FOREARM = (0.19 * VARIANT["arm_scale"],
                      0.16 * VARIANT["arm_scale"])   # J3 输出→J4 轴、J5 输出→J6 轴（R47 缩放）


def arm(side, torso_obj):
    s = 1 if side == "L" else -1
    q = POSE["arm_" + side]
    n = "arm_" + side
    k = "arm_" + side
    yax = "Y" if s > 0 else "-Y"
    M = ARM_MODELS
    jn = [f"{n}_J1_shoulder_pitch", f"{n}_J2_shoulder_roll", f"{n}_J3_upperarm_yaw",
          f"{n}_J4_elbow", f"{n}_J5_forearm_yaw", f"{n}_J6_wrist_pitch",
          f"{n}_J7_wrist_roll"]
    sh = helper(n + "_shoulder", torso_obj, (0, s * SHOULDER_Y, SHOULDER_Z))

    # J1 肩俯仰（轴 Y，固定在躯干肩梁上）
    L1 = ACT_MODELS[M[0]][1]
    c1 = 0.025
    actuator(n + "_J1", sh, M[0], loc=(0, s * c1, 0), axis=yax, drives=jn[0])
    Part(n + "_shoulder_cap", MAT["shell"], sh, coll="Shell") \
        .sph(0.062, loc=(0, s * 0.01, 0), scale=(1, 0.9, 1)).done(smooth=True)
    j1 = joint(jn[0], sh, (0, s * (c1 + L1 / 2), 0), (0, q[0], 0),
               key=k, axis="Y", index=0)

    # 肩部支架：A 板贴 J1 输出法兰，B 板（后板）托住 J2 后盖，垫块支撑 J2 壳体
    R2, L2 = ACT_MODELS[M[1]][:2]
    y2 = 0.012 + R2
    br = Part(n + "_shoulder_bracket", MAT["alu"], j1, coll="Structure")
    br.box((0.1, 0.01, 0.1), loc=(0, s * 0.005, 0))
    br.box((0.01, y2 + R2, 0.07), loc=(-(L2 / 2 + 0.005), s * (y2 + R2) / 2, 0))
    br.box((0.06, 0.006, 0.03), loc=(0, s * 0.012, -0.03))
    iface(br.done(bevel=0.002), jn[0])
    screws(n + "_shoulder_screws", j1,
           [(-(L2 / 2 + 0.01), s * y2 + dy, dz) for dy, dz in
            ((0.03, 0.025), (-0.03, 0.025), (0.03, -0.025), (-0.03, -0.025))],
           "-X", 0.004)

    # J2 肩横滚（轴 X，输出朝前），U 型夹开档 130 mm，B 板在夹内
    actuator(n + "_J2", j1, M[1], loc=(0, s * y2, 0), axis="X", drives=jn[1])
    j2 = joint(jn[1], j1, (0, s * y2, 0), (q[1], 0, 0), key=k, axis="X", index=1)
    # 底板内表面距轴 76 mm > B 板绕 J2 轴的最大回转半径 71 mm
    d2 = R2 + 0.03
    yoke(n + "_J2", jn[1], j1, (0, s * y2, 0), j2, "X", 1, M[1], 0.13, d2,
         0.045, 0.075, rear=L2 / 2 + 0.01)

    # J3 上臂偏航（轴 -Z）：后盖贴 U 型夹底板
    R3, L3 = ACT_MODELS[M[2]][:2]
    z3 = -(d2 + 0.004) - L3 / 2
    actuator(n + "_J3", j2, M[2], loc=(0, 0, z3), axis="-Z", drives=jn[2])
    j3 = joint(jn[2], j2, (0, 0, z3 - L3 / 2), (0, 0, q[2]), key=k, axis="Z",
               index=2)

    # 上臂：法兰 + 碳管 + 鞍座 → J4 肘（轴 Y）
    R4, L4 = ACT_MODELS[M[3]][:2]
    ze = -UPPER_ARM
    iface(Part(n + "_upperarm_flange", MAT["alu"], j3, coll="Structure")
          .cyl(0.034, 0.01, loc=(0, 0, -0.005)).done(bevel=0.001), jn[2])
    t_top, t_bot = -0.01, ze + R4 + 0.02
    Part(n + "_upperarm_tube", MAT["carbon"], j3, coll="Structure") \
        .ring(0.022, 0.026, t_top - t_bot, loc=(0, 0, (t_top + t_bot) / 2)).done(
            spec="T700 碳管 φ52×4")
    Part(n + "_elbow_saddle", MAT["alu"], j3, coll="Structure") \
        .box((0.05, 0.05, 0.02), loc=(0, 0, ze + R4 + 0.01)).done(bevel=0.003)
    actuator(n + "_J4", j3, M[3], loc=(0, 0, ze), axis=yax, drives=jn[3])
    # 上臂壳下沿止于鞍座上方 5 mm，给肘部 −120° 折叠留出前臂让位空间
    sh_top, sh_bot = -0.0025, ze + R4 + 0.03
    Part(n + "_upperarm_shell", MAT["shell"], j3, coll="Shell") \
        .cyl(0.047, sh_top - sh_bot, loc=(0, 0, (sh_top + sh_bot) / 2),
             seg=40).done(smooth=True)
    cable(n + "_upperarm_cable", j3, [(0, 0, 0.0), (0.03, s * 0.01, -0.06),
                                      (0.03, s * 0.01, ze + 0.06),
                                      (0.0, s * 0.03, ze + 0.03)],
          0.0025, "cable_orange")
    j4 = joint(jn[3], j3, (0, 0, ze), (0, q[3], 0), key=k, axis="Y", index=3)
    d4 = R4 + 0.013
    yoke(n + "_J4", jn[3], j3, (0, 0, ze), j4, "Y", s, M[3], L4 + 0.017, d4,
         0.03, 0.065)

    # J5 前臂偏航（轴 -Z）；R46：6 自由度臂以同长度碳纤维隔套代替（无关节）
    R5, L5 = ACT_MODELS[M[4]][:2]
    z5 = -(d4 + 0.004) - L5 / 2
    if VARIANT["arm_dof"] >= 7:
        actuator(n + "_J5", j4, M[4], loc=(0, 0, z5), axis="-Z", drives=jn[4])
        j5 = joint(jn[4], j4, (0, 0, z5 - L5 / 2), (0, 0, q[4]), key=k, axis="Z",
                   index=4)
    else:
        Part(n + "_J5_spacer", MAT["carbon"], j4, coll="Structure") \
            .cyl(R5 * 0.9, L5, loc=(0, 0, z5), seg=40) \
            .cyl(R5, 0.008, loc=(0, 0, z5 + L5 / 2 - 0.004), seg=40) \
            .cyl(R5, 0.008, loc=(0, 0, z5 - L5 / 2 + 0.004), seg=40).done(
                bevel=0.001, spec="前臂隔套 T700（6 自由度版替代 J5）")
        j5 = helper(n + "_J5_fixed", j4, (0, 0, z5 - L5 / 2))

    # 前臂：碳管 + 鞍座 → J6 腕俯仰（轴 Y）
    R6, L6 = ACT_MODELS[M[5]][:2]
    zw = -FOREARM
    t_bot = zw + R6 + 0.02
    Part(n + "_forearm_tube", MAT["carbon"], j5, coll="Structure") \
        .ring(0.018, 0.022, -0.008 - t_bot, loc=(0, 0, (-0.008 + t_bot) / 2)).done(
            spec="T700 碳管 φ44×4")
    iface(Part(n + "_wrist_saddle", MAT["alu"], j5, coll="Structure")
          .cyl(0.03, 0.008, loc=(0, 0, -0.004))
          .box((0.05, 0.045, 0.02), loc=(0, 0, zw + R6 + 0.01)).done(bevel=0.002),
          jn[4])
    actuator(n + "_J6", j5, M[5], loc=(0, 0, zw), axis=yax, drives=jn[5])
    Part(n + "_forearm_shell", MAT["shell"], j5, coll="Shell") \
        .cone(0.04, 0.037, -zw - R6, loc=(0, 0, (zw + R6) / 2), seg=40).done(
            smooth=True)   # 下沿 R40 < 腕部 U 型夹侧板内侧 42.5 mm
    cable(n + "_forearm_cable", j5, [(0, 0, 0.0), (0.025, 0, -0.05),
                                     (0.025, 0, zw + 0.05), (0, s * 0.02, zw + 0.03)],
          0.002, "cable_orange")
    j6 = joint(jn[5], j5, (0, 0, zw), (0, q[5], 0), key=k, axis="Y", index=5)
    d6 = R6 + 0.01
    yoke(n + "_J6", jn[5], j5, (0, 0, zw), j6, "Y", s, M[5], L6 + 0.015, d6,
         0.025, 0.055)

    # J7 腕横滚（轴 -Z）→ 快换法兰 → 手
    R7, L7 = ACT_MODELS[M[6]][:2]
    z7 = -(d6 + 0.004) - L7 / 2
    actuator(n + "_J7", j6, M[6], loc=(0, 0, z7), axis="-Z", drives=jn[6])
    j7 = joint(jn[6], j6, (0, 0, z7 - L7 / 2), (0, 0, q[6]), key=k, axis="Z",
               index=6)
    if VARIANT["ee"] == "gripper":      # R45：平行夹爪（同一 ISO 9409 接口）
        family.gripper(globals_ns(), n + "_hand", j7, s, jn[6])
    else:
        hand(n + "_hand", j7, s, jn[6])
    cable(n + "_shoulder_cable", torso_obj,
          [(0.0, s * 0.1, SHOULDER_Z - 0.03), (-0.02, s * 0.15, SHOULDER_Z + 0.02),
           (-0.02, s * (SHOULDER_Y - 0.01), SHOULDER_Z + 0.02)], 0.004, "cable_orange")


# ---------------------------------------------------------------------------
# 头部 + 颈部
# ---------------------------------------------------------------------------
def head(torso_obj):
    nb = helper("neck_base", torso_obj, (0, 0, TORSO_H - 0.014))
    # 颈偏航 WJ-50（竖直，坐在躯干顶板上）
    Ly = ACT_MODELS["WJ-50"][1]
    actuator("neck_yaw_act", nb, "WJ-50", loc=(0, 0, Ly / 2), axis="Z",
             drives="neck_yaw")
    ny = joint("neck_yaw", nb, (0, 0, Ly), (0, 0, POSE["neck_yaw"]), 0.05,
               key="neck_yaw", axis="Z")
    # 俯仰支架：底板坐在偏航输出法兰上，两侧板夹俯仰模组（轴 Y，中心高 50 mm）
    PZ = 0.05
    iface(Part("neck_bracket", MAT["alu"], ny, coll="Structure")
          .box((0.07, 0.1, 0.008), loc=(0, 0, 0.004))
          .box((0.05, 0.008, PZ + 0.02), loc=(0, 0.046, (PZ + 0.02) / 2 + 0.004))
          .box((0.05, 0.008, PZ + 0.02), loc=(0, -0.046, (PZ + 0.02) / 2 + 0.004))
          .done(bevel=0.002), ["neck_yaw", "neck_pitch"])
    actuator("neck_pitch_act", ny, "WJ-50", loc=(0, -0.0145, PZ), axis="Y",
             drives="neck_pitch")
    iface(Part("neck_pitch_bearing", MAT["steel"], ny, coll="Actuators")
          .ring(0.008, 0.016, 0.008, loc=(0, 0.046, PZ), axis="Y")
          .done(spec="深沟球轴承 6002"), "neck_pitch")
    # 波纹管：套在偏航模组外，位于支架底板以上的颈部段（柔性件）
    bel = Part("neck_bellows", MAT["bellows"], nb, coll="Shell")
    for i in range(6):
        bel.torus(0.052, 0.005, loc=(0, 0, 0.004 + i * 0.0095), seg=40, seg2=8)
    flex(bel.done(smooth=True, spec="EPDM 波纹管 φ104"))
    npj = joint("neck_pitch", ny, (0, 0, PZ), (0, POSE["neck_pitch"], 0), 0.05,
                key="neck_pitch", axis="Y")
    # 俯仰输出支架：输出盘 → 竖板 → 头部安装板（R4），惰轮侧短轴
    Lp = ACT_MODELS["WJ-50"][1]
    yo = -0.0145 + Lp / 2          # 输出法兰面（Y）
    out = Part("neck_pitch_output", MAT["alu"], npj, coll="Structure")
    out.cyl(0.022, 0.006, loc=(0, yo + 0.003, 0), axis="Y", seg=32)
    out.box((0.04, 0.006, 0.07), loc=(0, yo + 0.003, 0.035))
    out.box((0.04, 0.006, 0.07), loc=(0, 0.036, 0.035))
    out.box((0.07, 0.078, 0.006), loc=(0, 0.0, 0.073))
    iface(out.done(bevel=0.001), "neck_pitch")
    iface(Part("neck_idler_shaft", MAT["steel"], npj, coll="Actuators")
          .cyl(0.008, 0.012, loc=(0, 0.042, 0), axis="Y", seg=16).done(), "neck_pitch")

    # 头部：安装板上方 40 mm 起为头壳下沿（R4 抬高）
    hd = helper("head", npj, (0.01, 0, 0.18))
    # 头部安装座：坐在俯仰输出安装板（npj z=0.076）上
    Part("head_mount_base", MAT["alu"], hd, coll="Structure") \
        .box((0.06, 0.06, 0.006), loc=(-0.01, 0, -0.101)) \
        .box((0.03, 0.03, 0.04), loc=(-0.01, 0, -0.078)).done(bevel=0.001)
    Part("head_shell", MAT["shell"], hd, coll="Shell") \
        .sph(1.0, scale=(0.105, 0.095, 0.1), seg=40).done(smooth=True)
    # 后脑通风槽
    hv = Part("head_rear_vents", MAT["chip"], hd, coll="Shell")
    for i in range(6):
        hz_ = -0.03 + i * 0.012
        hx_ = -0.105 * math.sqrt(max(0.0, 1 - (hz_ / 0.1) ** 2))
        hv.box((0.004, 0.05, 0.003), loc=(hx_, 0, hz_))
    hv.done(qty=6)
    Part("head_visor", MAT["glass"], hd, coll="Shell") \
        .sph(1.0, loc=(0.035, 0, -0.005), scale=(0.08, 0.085, 0.062), seg=40) \
        .done(smooth=True)
    Part("head_mount", MAT["alu"], hd, coll="Structure") \
        .box((0.06, 0.06, 0.008), loc=(-0.01, 0, -0.06)) \
        .box((0.008, 0.06, 0.1), loc=(-0.04, 0, -0.01)).done(bevel=0.002)
    # 双目相机 + 深度相机
    Part("stereo_cam_bar", MAT["alu_dark"], hd, coll="Sensors") \
        .box((0.02, 0.1, 0.02), loc=(0.085, 0, 0.01)).done(bevel=0.002)
    ln = Part("stereo_lenses", MAT["glass"], hd, coll="Sensors")
    for y in (-0.035, 0.035):
        ln.cyl(0.009, 0.008, loc=(0.097, y, 0.01), axis="X", seg=24)
    ln.cyl(0.006, 0.008, loc=(0.097, 0, -0.025), axis="X", seg=20)
    ln.done()
    Part("depth_cam", MAT["black"], hd, coll="Sensors") \
        .box((0.02, 0.06, 0.015), loc=(0.085, 0, -0.025)).done(bevel=0.002)
    Part("eye_leds", MAT["led_white"], hd, coll="Sensors") \
        .cyl(0.012, 0.003, loc=(0.108, 0.035, 0.01), axis="X", seg=24) \
        .cyl(0.012, 0.003, loc=(0.108, -0.035, 0.01), axis="X", seg=24).done()
    # 头部计算板 + 风扇 + 扬声器 + 麦克风阵列
    Part("head_compute_pcb", MAT["pcb"], hd, coll="Electronics") \
        .box((0.002, 0.08, 0.07), loc=(0.0, 0, 0.0)).done()
    Part("head_compute_chip", MAT["chip"], hd, coll="Electronics") \
        .box((0.004, 0.03, 0.03), loc=(0.003, 0, 0.005)).done()
    Part("head_fan", MAT["black"], hd, coll="Electronics") \
        .ring(0.016, 0.02, 0.01, loc=(-0.03, 0, 0.03), axis="X") \
        .cyl(0.006, 0.01, loc=(-0.03, 0, 0.03), axis="X").done()
    sp = Part("head_speakers", MAT["black"], hd, coll="Electronics")
    for y in (-0.08, 0.08):
        sp.cyl(0.018, 0.008, loc=(-0.01, y, -0.01), axis="Y")
    sp.done()
    Part("mic_board", MAT["pcb"], hd, coll="Electronics") \
        .cyl(0.045, 0.002, loc=(0, 0, 0.085), seg=32).done()
    mic = Part("mic_array", MAT["steel"], hd, coll="Sensors")
    for x, y, _ in radial(6, 0.038):
        mic.cyl(0.004, 0.004, loc=(x, y, 0.088), seg=12)
    mic.done()
    Part("head_status_led", MAT["led_green"], hd, coll="Sensors") \
        .torus(0.05, 0.002, loc=(-0.02, 0, 0.09), rot=(0, -12, 0), seg=40, seg2=6) \
        .done()
    cable("neck_cable", ny, [(0, 0.02, -0.06), (-0.02, 0.02, 0.0),
                             (-0.03, 0.0, 0.08)], 0.003, "cable_orange")
    return hd


# ---------------------------------------------------------------------------
# 场景：地面、相机、灯光、世界、渲染
# ---------------------------------------------------------------------------
def scene_setup():
    sc = bpy.context.scene
    Part("floor", MAT["floor"], None, coll="Scene") \
        .box((8, 8, 0.02), loc=(0, 0, -0.01)).done()

    cam_d = bpy.data.cameras.new("Camera")
    cam_d.lens = 50
    cam = bpy.data.objects.new("Camera", cam_d)
    link(cam, "Scene")
    cam.location = (2.9, -2.3, 1.55)
    tgt = bpy.data.objects.new("CameraTarget", None)
    link(tgt, "Helpers")
    tgt.location = (0.05, 0, 0.9)
    tc = cam.constraints.new("TRACK_TO")
    tc.target = tgt
    tc.track_axis = "TRACK_NEGATIVE_Z"
    tc.up_axis = "UP_Y"
    sc.camera = cam

    for nm, loc, energy, size in (("KeyLight", (3, -2, 4), 900, 2.0),
                                  ("FillLight", (-2.5, -3, 2.5), 350, 3.0),
                                  ("RimLight", (-1.5, 3, 3.5), 600, 1.5)):
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy, ld.size = energy, size
        lo = bpy.data.objects.new(nm, ld)
        link(lo, "Scene")
        lo.location = loc
        c = lo.constraints.new("TRACK_TO")
        c.target = tgt
        c.track_axis = "TRACK_NEGATIVE_Z"
        c.up_axis = "UP_Y"

    if sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.06, 0.065, 0.075, 1.0)
        bg.inputs[1].default_value = 1.0

    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            continue
    sc.render.resolution_x, sc.render.resolution_y = 1600, 1200
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.eevee.taa_render_samples = 32
    except AttributeError:
        pass
    try:
        sc.view_settings.view_transform = "AgX"
    except TypeError:
        sc.view_settings.view_transform = "Filmic"
    sc.unit_settings.system = "METRIC"


def set_viewport_shading():
    """GUI 模式下切换为材质预览，便于看到半透明外壳下的内部结构。"""
    scr = getattr(bpy.context, "screen", None)
    if scr is None:
        return
    for area in scr.areas:
        if area.type == "VIEW_3D":
            for sp in area.spaces:
                if sp.type == "VIEW_3D":
                    sp.shading.type = "MATERIAL"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    reset_scene()
    COLL.clear()
    MAT.clear()
    JREG.clear()
    YOKES.clear()
    for c in ("Shell", "Structure", "Actuators", "Electronics", "Sensors",
              "Cables", "Labels", "Joints", "Helpers", "Scene"):   # Accessories 按需创建
        get_coll(c)
    build_materials()

    root = empty("WDH1_root", None, (0, 0, 0), size=0.3, coll="Joints")
    b = base(root)
    # 躯干高度调节：升降柱（默认）/ 折叠腿 / 固定立柱（R43–R44）
    car = family.build_torso_mount(globals_ns(), b) or lift(b)
    t = torso(car)
    arm("L", t)
    arm("R", t)
    head(t)
    # R5：组件细化（wdh1_detail.py，按 components/*.md 编号）
    done = detail.run(globals(), DETAIL_SEL)
    print(f"[WDH-1] R5 已应用组件: {', '.join(done) or '无'}")
    scene_setup()

    # 关节/辅助空物体默认在渲染中隐藏
    for cn in ("Joints", "Helpers"):
        get_coll(cn).hide_render = True
    if "Accessories" in COLL:     # 配套设备只在 .blend 中查看，不进整机渲染
        COLL["Accessories"].hide_render = True

    # R1：关节限位 + 工程数据
    n_j = eng.apply_joint_limits()
    recs = eng.collect()
    n_bom = eng.write_bom(recs, BOM_PATH)
    eng.write_joints_csv(JOINTS_PATH)
    use = eng.write_actuators_csv(ACTS_PATH, ACT_MODELS)
    print(f"[WDH-1] 关节模组用量 {use} → {ACTS_PATH}")
    if "Accessories" in COLL:     # R5 P2-4 / P3：配套设备单独出 BOM
        n_acc = eng.write_bom(eng.collect(only="Accessories"), ACC_BOM_PATH)
        print(f"[WDH-1] 配套设备 BOM {n_acc} 项 → {ACC_BOM_PATH}")
    summ = eng.write_summary(recs, SUMMARY_PATH, n_bom)
    print(f"[WDH-1] 关节 {n_j} 个，BOM 物料 {n_bom} 项 → {BOM_PATH}")
    print(f"[WDH-1] 整机估算质量 {summ['total_mass_kg']} kg，"
          f"重心 {summ['cog_m']}，外形 {summ['bbox_m']['size']} m")

    n_obj = len(bpy.data.objects)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"[WDH-1] objects: {n_obj}, saved: {BLEND_PATH}")

    # R3：交付流水线
    if DO_CHECK:
        res = eng.check_poses(CHECK_POSES, set_pose, CHECK_PATH)
        print(f"[WDH-1] 多姿态干涉 {res} → {CHECK_PATH}")
        recs = eng.collect()      # 姿态已恢复，刷新几何供后续导出
    if DO_EXPORT:
        p, n_l, n_jt = eng.export_urdf(recs, URDF_DIR)
        print(f"[WDH-1] URDF {n_l} 连杆 / {n_jt} 关节 → {p}")
        if eng.export_glb(GLB_PATH):
            print(f"[WDH-1] GLB → {GLB_PATH}")
        # R29：网页 3D 查看器（热点坐标 + 单页 HTML）
        print(f"[WDH-1] hotspots → {showcase.write_hotspots(OUT_DIR)}")
        sys.path.insert(0, os.path.join(OUT_DIR, "tools"))
        import make_viewer
        importlib.reload(make_viewer)
        print(f"[WDH-1] viewer → {make_viewer.build(OUT_DIR)}")
    # R6–R8：画质、材质、场景（在工程导出之后，不影响 BOM / URDF / GLB）
    if DO_VISUAL:
        visual.apply(globals(), VIS)
        if SMOKE:
            bpy.context.scene.render.resolution_percentage = 34
        if SHOW["livery"]:
            showcase.apply_livery(globals(), SHOW["livery"])
        bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    if DO_RENDER:
        bpy.context.scene.render.filepath = RENDER_PATH
        bpy.ops.render.render(write_still=True)
        print(f"[WDH-1] rendered: {RENDER_PATH}")
    if DO_SHOTS:
        for p in visual.render_shots(OUT_DIR, VIS):
            print(f"[WDH-1] shot → {p}")
    if DO_VIEWS:
        with visual.env_hidden():
            for p in eng.render_views(OUT_DIR):
                print(f"[WDH-1] view → {p}")
    if DO_SECTION:
        with visual.env_hidden():
            p = eng.render_section(OUT_DIR)
        if p:
            print(f"[WDH-1] section → {p}")
    if DO_CUTAWAY:
        for p in visual.render_cutaway(globals(), OUT_DIR, VIS):
            print(f"[WDH-1] cutaway → {p}")
    if DO_SHOWCASE:     # R13–R28 展示图（--all 时全部执行，短片除外）
        showcase.run(globals(), ARGS + (["--showcase"] if ALL else []), OUT_DIR)
    if DO_TURNTABLE:
        p = visual.render_turntable(OUT_DIR, VIS)
        if p:
            print(f"[WDH-1] turntable → {p}")
    if DO_EXPLODE:
        saved = eng.explode(recs)
        bpy.ops.wm.save_as_mainfile(filepath=EXPLODED_PATH, copy=True)
        eng.restore(saved)
        print(f"[WDH-1] exploded → {EXPLODED_PATH}")
    if DO_REPORT:     # R12：汇总 HTML
        try:
            import tools.make_report as rep
        except ImportError:
            sys.path.insert(0, os.path.join(OUT_DIR, "tools"))
            import make_report as rep
        importlib.reload(rep)
        print(f"[WDH-1] report → {rep.build(OUT_DIR)}")
    if not bpy.app.background:
        set_viewport_shading()


if __name__ == "__main__":
    main()
