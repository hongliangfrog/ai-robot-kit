"""
WDH-1 轮式双臂人形机器人 —— Blender 参数化建模 / 装配 / 渲染 / 导出 流水线

用法 (无界面):
    blender -b -P blender/build_robot.py                 # 完整构建 (建模 + 导出 + 高质量渲染)
    blender -b -P blender/build_robot.py -- --preview    # 快速预览渲染 (低采样/半分辨率)
    blender -b -P blender/build_robot.py -- --no-render  # 只建模和导出, 不渲染

产出目录: deliverables/
    WDH-1.blend            可编辑装配模型 (关节层级 + 限位 + 演示动画 + 影棚 + 相机)
    exports/WDH-1.glb      通用交换格式 (含演示动画)
    urdf/                  URDF + 各连杆 STL, 可直接用于 ROS / Isaac / MuJoCo 转换
    renders/*.png          产品效果图 / 三视图
    spec.json              自动统计的尺寸、自由度、关节表
"""
import bpy
import bmesh
import json
import math
import os
import sys
import importlib
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C  # noqa: E402

importlib.reload(C)

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
PREVIEW = "--preview" in ARGS
NO_RENDER = "--no-render" in ARGS

OUT = os.path.normpath(os.path.join(HERE, "..", "deliverables"))
for sub in ("", "exports", "renders", "urdf", os.path.join("urdf", "meshes")):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

rad = math.radians
AXIS_IDX = {"X": 0, "Y": 1, "Z": 2}
AXIS_VEC = {"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}

# ============================================================================ 场景初始化
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"

ROBOT_COL = bpy.data.collections.new(C.ROBOT_NAME)
STUDIO_COL = bpy.data.collections.new("Studio")
scene.collection.children.link(ROBOT_COL)
scene.collection.children.link(STUDIO_COL)

# ============================================================================ 材质
MAT = {}


def make_material(name, props):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    for key, val in props.items():
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = val
    m.diffuse_color = props["Base Color"]
    if "Metallic" in props:
        m.metallic = props["Metallic"]
    if "Roughness" in props:
        m.roughness = props["Roughness"]
    return m


for _n, _p in C.MATERIALS.items():
    MAT[_n] = make_material(_n, _p)

# ============================================================================ 连杆 / 关节
LINKS = {}   # link_name -> {obj, world}
JOINTS = {}  # joint_name -> {...}
MIRROR_AXES = ("Y", "Z")  # 右臂中需要取反的旋转轴


def add_root():
    root = bpy.data.objects.new("base_link", None)
    root.empty_display_type = "ARROWS"
    root.empty_display_size = 0.15
    ROBOT_COL.objects.link(root)
    LINKS["base_link"] = dict(obj=root, world=Vector((0, 0, 0)))


def add_joint(name, parent_link, world, jtype, axis, limits=None, effort=10.0, velocity=2.0):
    """在世界坐标 world 处创建关节 (Empty)。静止位姿下所有关节无旋转, 故局部偏移 = 世界坐标差。"""
    world = Vector(world)
    link_name = f"{name}_link"
    ob = bpy.data.objects.new(link_name, None)
    ob.empty_display_type = "ARROWS"
    ob.empty_display_size = 0.05
    ROBOT_COL.objects.link(ob)
    parent = LINKS[parent_link]
    ob.parent = parent["obj"]
    rest = world - parent["world"]
    ob.location = rest
    ob.rotation_mode = "XYZ"
    i = AXIS_IDX[axis]
    ob.lock_location = (True, True, True)
    ob.lock_rotation = (True, True, True)
    if jtype == "prismatic":
        ll = list(ob.lock_location)
        ll[i] = False
        ob.lock_location = ll
        c = ob.constraints.new("LIMIT_LOCATION")
        c.owner_space = "LOCAL"
        c.use_transform_limit = True
        a = axis.lower()
        setattr(c, f"use_min_{a}", True)
        setattr(c, f"use_max_{a}", True)
        setattr(c, f"min_{a}", rest[i] + limits[0])
        setattr(c, f"max_{a}", rest[i] + limits[1])
    else:
        lr = list(ob.lock_rotation)
        lr[i] = False
        ob.lock_rotation = lr
        if jtype == "revolute":
            c = ob.constraints.new("LIMIT_ROTATION")
            c.owner_space = "LOCAL"
            c.use_transform_limit = True
            a = axis.lower()
            setattr(c, f"use_limit_{a}", True)
            setattr(c, f"min_{a}", rad(limits[0]))
            setattr(c, f"max_{a}", rad(limits[1]))
    ob["joint_type"] = jtype
    ob["joint_axis"] = axis
    if limits:
        ob["joint_limits"] = list(limits)
    LINKS[link_name] = dict(obj=ob, world=world.copy())
    JOINTS[name] = dict(link=link_name, parent=parent_link, type=jtype, axis=axis,
                        limits=limits, rest=rest.copy(), world=world.copy(),
                        effort=effort, velocity=velocity)
    return link_name


# ============================================================================ 几何基元 (bmesh)
def _orient(bm, axis):
    if axis == "X":
        bmesh.ops.transform(bm, matrix=Matrix.Rotation(math.pi / 2, 4, "Y"), verts=bm.verts)
    elif axis == "Y":
        bmesh.ops.transform(bm, matrix=Matrix.Rotation(-math.pi / 2, 4, "X"), verts=bm.verts)


def bm_box(sx, sy, sz):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    return bm


def bm_cyl(r, depth, axis="Z", seg=48, r_top=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg,
                          radius1=r, radius2=r if r_top is None else r_top, depth=depth)
    _orient(bm, axis)
    return bm


def bm_ellipsoid(rx, ry, rz, u=24, v=12):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0)
    bmesh.ops.scale(bm, vec=(rx, ry, rz), verts=bm.verts)
    return bm


def part(name, bm, loc, mat, link, bevel=0.002, seg=3, smooth=True):
    """由 bmesh 生成零件, 挂到连杆 link 下 (loc 为静止位姿世界坐标)。"""
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    ob = bpy.data.objects.new(name, me)
    ROBOT_COL.objects.link(ob)
    ob.parent = LINKS[link]["obj"]
    ob.location = Vector(loc) - LINKS[link]["world"]
    me.materials.append(MAT[mat])
    if bevel > 0:
        m = ob.modifiers.new("Bevel", "BEVEL")
        m.width = bevel
        m.segments = seg
        m.limit_method = "ANGLE"
        m.harden_normals = True
    return ob


def text_part(name, body, size, loc, mat, link):
    cu = bpy.data.curves.new(name + "_curve", "FONT")
    cu.body = body
    cu.size = size
    cu.extrude = 0.0008
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    tmp = bpy.data.objects.new(name + "_tmp", cu)
    scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    me.transform(Matrix.Rotation(math.pi / 2, 4, "X"))  # 文字面朝 -Y (正前方)
    ob = bpy.data.objects.new(name, me)
    ROBOT_COL.objects.link(ob)
    ob.parent = LINKS[link]["obj"]
    ob.location = Vector(loc) - LINKS[link]["world"]
    me.materials.append(MAT[mat])
    return ob


# ============================================================================ 建模: 底盘
def build_base():
    B = C.BASE
    W, L = B["width"], B["length"]
    lk = "base_link"
    frame_h = B["shell_bottom"] - B["clearance"]
    part("chassis_frame", bm_box(W - 0.04, L - 0.02, frame_h),
         (0, 0, B["clearance"] + frame_h / 2), "frame_graphite", lk, bevel=0.01)
    shell_h = B["top"] - B["shell_bottom"]
    part("base_shell", bm_box(W, L, shell_h),
         (0, 0, B["shell_bottom"] + shell_h / 2), "shell_white", lk, bevel=0.06, seg=6)
    part("top_deck", bm_box(W - 0.06, L - 0.06, 0.012), (0, 0, B["top"] + 0.002),
         "frame_graphite", lk, bevel=0.004)
    # 前后防撞条
    for tag, sy in (("front", -1), ("rear", 1)):
        part(f"bumper_{tag}", bm_box(W - 0.04, 0.035, 0.05),
             (0, sy * (L / 2 + 0.002), 0.10), "rubber_black", lk, bevel=0.012)
    # 前部传感器条: 深度相机 + 状态灯
    fy = -L / 2
    part("sensor_bar", bm_box(0.34, 0.012, 0.05), (0, fy - 0.002, 0.205), "frame_graphite", lk, bevel=0.006)
    for i, x in enumerate((-0.06, 0.06)):
        part(f"base_cam_lens_{i}", bm_cyl(0.012, 0.01, "Y", 32), (x, fy - 0.009, 0.205), "lens_black", lk, bevel=0.002)
    part("base_cam_ir", bm_cyl(0.007, 0.01, "Y", 24), (0, fy - 0.009, 0.205), "lens_black", lk, bevel=0.001)
    part("base_led_front", bm_box(0.30, 0.006, 0.01), (0, fy - 0.001, 0.262), "led_cyan", lk, bevel=0.002)
    for sx in (-1, 1):
        part(f"base_led_side_{'L' if sx > 0 else 'R'}", bm_box(0.006, 0.34, 0.01),
             (sx * (W / 2 + 0.001), 0, 0.262), "led_cyan", lk, bevel=0.002)
        part(f"base_accent_{'L' if sx > 0 else 'R'}", bm_box(0.006, 0.10, 0.05),
             (sx * (W / 2 + 0.001), 0, 0.20), "accent_orange", lk, bevel=0.004)
    # 360° 激光雷达
    part("lidar_body", bm_cyl(0.042, 0.035, "Z", 48), (0, -0.21, 0.326), "frame_graphite", lk, bevel=0.006)
    part("lidar_window", bm_cyl(0.040, 0.022, "Z", 48), (0, -0.21, 0.354), "visor_glass", lk, bevel=0.003)
    part("lidar_cap", bm_cyl(0.042, 0.01, "Z", 48), (0, -0.21, 0.37), "frame_graphite", lk, bevel=0.003)
    # 急停 + 充电口
    part("estop_base", bm_cyl(0.034, 0.016, "Z", 40), (0.15, 0.23, 0.316), "estop_yellow", lk, bevel=0.004)
    part("estop_button", bm_cyl(0.025, 0.022, "Z", 40), (0.15, 0.23, 0.335), "estop_red", lk, bevel=0.008)
    part("charge_port", bm_box(0.08, 0.01, 0.04), (-0.12, L / 2 + 0.002, 0.22), "frame_graphite", lk, bevel=0.005)
    part("charge_contacts", bm_box(0.05, 0.004, 0.01), (-0.12, L / 2 + 0.008, 0.22), "joint_alu", lk, bevel=0.001)


def build_wheels():
    Wh = C.WHEEL
    R, wd, rr = Wh["radius"], Wh["width"], Wh["roller_r"]
    # X 型麦克纳姆布置: 左前/右后 与 右前/左后 辊子方向相反
    for tag, sx, sy, hand in (("fl", 1, -1, 1), ("fr", -1, -1, -1), ("rl", 1, 1, -1), ("rr", -1, 1, 1)):
        cx, cy, cz = sx * Wh["x"], sy * Wh["y"], R
        # 轮毂电机壳体 (固定在底盘)
        part(f"wheel_motor_{tag}", bm_cyl(0.045, 0.03, "X", 40),
             (sx * (Wh["x"] - wd / 2 - 0.012), cy, cz), "joint_alu", "base_link", bevel=0.004)
        # 挡泥板
        part(f"fender_{tag}", bm_box(wd + 0.02, 2 * R + 0.05, 0.03),
             (cx, cy, 2 * R + 0.035), "shell_white", "base_link", bevel=0.012)
        lk = add_joint(f"wheel_{tag}", "base_link", (cx, cy, cz), "continuous", "X",
                       effort=25.0, velocity=20.0)
        part(f"wheel_hub_{tag}", bm_cyl(0.05, wd - 0.01, "X", 48), (cx, cy, cz), "joint_alu", lk, bevel=0.004)
        for side in (-1, 1):
            part(f"wheel_plate_{tag}_{side + 1}", bm_cyl(0.066, 0.008, "X", 48),
                 (cx + side * (wd / 2 - 0.004), cy, cz), "frame_graphite", lk, bevel=0.002)
        part(f"wheel_cap_{tag}", bm_cyl(0.022, 0.006, "X", 32),
             (cx + sx * (wd / 2 + 0.002), cy, cz), "accent_orange", lk, bevel=0.002)
        n = Wh["rollers"]
        rc = R - rr
        for i in range(n):
            th = 2 * math.pi * i / n
            tangent = Vector((0, -math.sin(th), math.cos(th)))
            d = (Vector((1, 0, 0)) + hand * tangent).normalized()
            bm = bm_ellipsoid(rr, rr, wd * 0.46, 20, 10)
            bmesh.ops.transform(bm, matrix=d.to_track_quat("Z", "Y").to_matrix().to_4x4(), verts=bm.verts)
            part(f"roller_{tag}_{i:02d}", bm,
                 (cx, cy + rc * math.cos(th), cz + rc * math.sin(th)), "rubber_black", lk, bevel=0)


# ============================================================================ 建模: 升降柱 / 腰 / 躯干 / 头
def build_body():
    y0 = C.LIFT["y"]
    z0, zs = C.LIFT["z0"], C.LIFT["sleeve_top"]
    wz = C.WAIST_Z
    sleeve_h = zs - z0
    part("lift_sleeve", bm_box(0.18, 0.15, sleeve_h), (0, y0, z0 + sleeve_h / 2), "shell_white", "base_link",
         bevel=0.03, seg=5)
    part("lift_collar", bm_box(0.19, 0.16, 0.02), (0, y0, zs), "frame_graphite", "base_link", bevel=0.008)

    lim = C.BODY_LIMITS
    lk = add_joint("lift", "base_link", (0, y0, z0), "prismatic", lim["lift"][0], lim["lift"][1:],
                   effort=800.0, velocity=0.10)
    col_h = wz - z0
    part("lift_column", bm_box(0.12, 0.10, col_h), (0, y0, z0 + col_h / 2), "joint_alu", lk, bevel=0.01)
    part("lift_slot", bm_box(0.035, 0.004, 0.22), (0, y0 - 0.051, wz - 0.16), "frame_graphite", lk, bevel=0.001)
    for sx in (-1, 1):
        part(f"waist_yoke_{sx + 1}", bm_box(0.02, 0.10, 0.12), (sx * 0.12, y0, wz - 0.01), "frame_graphite", lk,
             bevel=0.006)
    part("waist_yoke_bar", bm_box(0.26, 0.09, 0.03), (0, y0, wz - 0.075), "frame_graphite", lk, bevel=0.006)

    lk = add_joint("waist_pitch", lk, (0, y0, wz), "revolute", lim["waist_pitch"][0], lim["waist_pitch"][1:],
                   effort=150.0, velocity=1.5)
    part("waist_actuator", bm_cyl(0.065, 0.22, "X", 64), (0, y0, wz), "joint_alu", lk, bevel=0.006)
    for sx in (-1, 1):
        part(f"waist_ring_{sx + 1}", bm_cyl(0.067, 0.012, "X", 64), (sx * 0.085, y0, wz), "accent_orange", lk,
             bevel=0.002)
    part("abdomen", bm_box(0.22, 0.16, 0.14), (0, y0, 0.97), "frame_graphite", lk, bevel=0.02)

    ch = C.CHEST
    cz, cw, cd, chh = ch["center_z"], ch["width"], ch["depth"], ch["height"]
    front = y0 - cd / 2
    part("chest_shell", bm_box(cw, cd, chh), (0, y0, cz), "shell_white", lk, bevel=0.06, seg=6)
    part("chest_panel", bm_box(0.24, 0.012, 0.15), (0, front - 0.002, cz + 0.005), "frame_graphite", lk, bevel=0.01)
    part("chest_led", bm_box(0.17, 0.004, 0.008), (0, front - 0.009, cz + 0.055), "led_cyan", lk, bevel=0.002)
    text_part("chest_logo", C.ROBOT_NAME, 0.042, (0, front - 0.0085, cz - 0.01), "shell_white", lk)
    for sx in (-1, 1):
        part(f"chest_accent_{sx + 1}", bm_box(0.018, 0.012, 0.15), (sx * 0.135, front - 0.002, cz + 0.005),
             "accent_orange", lk, bevel=0.004)
    back = y0 + cd / 2
    part("battery_pack", bm_box(0.30, 0.08, 0.22), (0, back + 0.03, cz - 0.02), "frame_graphite", lk, bevel=0.02)
    part("battery_led", bm_box(0.10, 0.004, 0.008), (0, back + 0.071, cz + 0.05), "led_cyan", lk, bevel=0.002)
    part("battery_handle", bm_box(0.16, 0.02, 0.02), (0, back + 0.08, cz + 0.07), "joint_alu", lk, bevel=0.008)
    part("neck_mount", bm_cyl(0.06, 0.02, "Z", 48), (0, y0, C.NECK_Z), "frame_graphite", lk, bevel=0.004)
    torso = lk

    # 颈部 2 自由度 + 头
    lk = add_joint("neck_yaw", torso, (0, y0, C.NECK_Z), "revolute", lim["neck_yaw"][0], lim["neck_yaw"][1:],
                   effort=8.0, velocity=3.0)
    nh = C.NECK_PITCH_Z - C.NECK_Z
    part("neck", bm_cyl(0.038, nh, "Z", 48), (0, y0, C.NECK_Z + nh / 2), "joint_alu", lk, bevel=0.004)
    lk = add_joint("neck_pitch", lk, (0, y0, C.NECK_PITCH_Z), "revolute", lim["neck_pitch"][0],
                   lim["neck_pitch"][1:], effort=8.0, velocity=3.0)
    part("neck_pitch_actuator", bm_cyl(0.03, 0.09, "X", 40), (0, y0, C.NECK_PITCH_Z), "frame_graphite", lk,
         bevel=0.004)
    H = C.HEAD
    hz = H["center_z"]
    hf = y0 - H["depth"] / 2
    part("head_shell", bm_box(H["width"], H["depth"], H["height"]), (0, y0, hz), "shell_white", lk,
         bevel=0.05, seg=6)
    part("visor", bm_box(0.20, 0.02, 0.09), (0, hf, hz + 0.005), "visor_glass", lk, bevel=0.02, seg=4)
    for sx in (-1, 1):
        part(f"eye_{sx + 1}", bm_box(0.045, 0.004, 0.013), (sx * 0.045, hf - 0.0105, hz + 0.008), "led_cyan", lk,
             bevel=0.006, seg=3)
        part(f"stereo_cam_{sx + 1}", bm_cyl(0.008, 0.004, "Y", 24), (sx * 0.078, hf - 0.0105, hz + 0.03),
             "lens_black", lk, bevel=0.001)
        part(f"ear_{sx + 1}", bm_cyl(0.042, 0.02, "X", 48), (sx * (H["width"] / 2 + 0.004), y0, hz), "joint_alu",
             lk, bevel=0.004)
        part(f"ear_ring_{sx + 1}", bm_cyl(0.026, 0.024, "X", 48), (sx * (H["width"] / 2 + 0.005), y0, hz),
             "accent_orange", lk, bevel=0.003)
    return torso


# ============================================================================ 建模: 7 自由度手臂 + 平行夹爪
def arm_limits(name, side):
    axis, lo, hi = C.ARM_LIMITS[name]
    if side == "R" and axis in MIRROR_AXES:
        lo, hi = -hi, -lo
    return axis, (lo, hi)


def build_arm(side, torso):
    s = 1 if side == "L" else -1
    A = C.ARM
    y0 = C.LIFT["y"]
    sx0 = s * A["shoulder_x"]
    x = s * (A["shoulder_x"] + A["roll_dx"])
    z_sh = A["shoulder_z"]
    z_yaw = z_sh + A["yaw_dz"]
    z_el = z_yaw + A["elbow_dz"]
    z_wy = z_el + A["wrist_yaw_dz"]
    z_wp = z_wy + A["wrist_pitch_dz"]
    z_wr = z_wp + A["wrist_roll_dz"]
    sfx = f"_{side}"
    E = {"shoulder_pitch": (80, 2.5), "shoulder_roll": (80, 2.5), "shoulder_yaw": (40, 3.0),
         "elbow": (40, 3.0), "wrist_yaw": (12, 4.0), "wrist_pitch": (12, 4.0), "wrist_roll": (12, 4.0)}

    def J(name, parent, pos):
        axis, lim = arm_limits(name, side)
        return add_joint(name + sfx, parent, pos, "revolute", axis, lim, effort=E[name][0], velocity=E[name][1])

    half_chest = C.CHEST["width"] / 2
    part("shoulder_mount" + sfx, bm_cyl(0.062, 0.03, "X", 48), (s * (half_chest + 0.01), y0, z_sh),
         "frame_graphite", torso, bevel=0.004)
    # 肩 pitch
    lk = J("shoulder_pitch", torso, (sx0, y0, z_sh))
    part("sp_actuator" + sfx, bm_cyl(0.058, 0.07, "X", 64), (sx0, y0, z_sh), "joint_alu", lk, bevel=0.006)
    part("sp_ring" + sfx, bm_cyl(0.06, 0.01, "X", 64), (sx0 - s * 0.022, y0, z_sh), "accent_orange", lk, bevel=0.002)
    part("sp_bracket" + sfx, bm_box(0.03, 0.07, 0.07), (s * (A["shoulder_x"] + 0.04), y0, z_sh),
         "frame_graphite", lk, bevel=0.006)
    part("sr_actuator" + sfx, bm_cyl(0.05, 0.10, "Y", 64), (x, y0, z_sh), "joint_alu", lk, bevel=0.006)
    part("sr_cap" + sfx, bm_cyl(0.03, 0.006, "Y", 40), (x, y0 - 0.052, z_sh), "accent_orange", lk, bevel=0.002)
    # 肩 roll
    lk = J("shoulder_roll", lk, (x, y0, z_sh))
    collar_top, collar_bot = z_sh - 0.05, z_yaw + 0.005
    part("upper_collar" + sfx, bm_cyl(0.045, collar_top - collar_bot, "Z", 48),
         (x, y0, (collar_top + collar_bot) / 2), "frame_graphite", lk, bevel=0.004)
    # 肩 yaw (上臂)
    lk = J("shoulder_yaw", lk, (x, y0, z_yaw))
    part("sy_ring" + sfx, bm_cyl(0.048, 0.01, "Z", 48), (x, y0, z_yaw - 0.005), "accent_orange", lk, bevel=0.002)
    ua_top, ua_bot = z_yaw - 0.01, z_el + 0.015
    part("upper_arm" + sfx, bm_cyl(0.044, ua_top - ua_bot, "Z", 48, r_top=0.05),
         (x, y0, (ua_top + ua_bot) / 2), "shell_white", lk, bevel=0.01)
    part("elbow_actuator" + sfx, bm_cyl(0.048, 0.10, "X", 64), (x, y0, z_el), "joint_alu", lk, bevel=0.006)
    # 肘
    lk = J("elbow", lk, (x, y0, z_el))
    fa_top, fa_bot = z_el - 0.02, z_wy + 0.01
    part("forearm" + sfx, bm_cyl(0.036, fa_top - fa_bot, "Z", 48, r_top=0.042),
         (x, y0, (fa_top + fa_bot) / 2), "shell_white", lk, bevel=0.01)
    part("forearm_ring" + sfx, bm_cyl(0.038, 0.01, "Z", 48), (x, y0, fa_bot + 0.012), "accent_orange", lk,
         bevel=0.002)
    part("wy_housing" + sfx, bm_cyl(0.036, 0.02, "Z", 48), (x, y0, z_wy + 0.005), "frame_graphite", lk, bevel=0.003)
    # 腕 yaw
    lk = J("wrist_yaw", lk, (x, y0, z_wy))
    part("wrist_link" + sfx, bm_cyl(0.033, z_wy - z_wp - 0.01, "Z", 48), (x, y0, (z_wy + z_wp) / 2),
         "joint_alu", lk, bevel=0.003)
    part("wp_actuator" + sfx, bm_cyl(0.03, 0.078, "X", 48), (x, y0, z_wp), "frame_graphite", lk, bevel=0.004)
    # 腕 pitch
    lk = J("wrist_pitch", lk, (x, y0, z_wp))
    part("wp_output" + sfx, bm_cyl(0.028, z_wp - z_wr, "Z", 48), (x, y0, (z_wp + z_wr) / 2), "joint_alu", lk,
         bevel=0.003)
    # 腕 roll (手掌)
    lk = J("wrist_roll", lk, (x, y0, z_wr))
    part("hand_flange" + sfx, bm_cyl(0.036, 0.012, "Z", 48), (x, y0, z_wr - 0.006), "joint_alu", lk, bevel=0.003)
    palm_z = z_wr - 0.037
    part("palm" + sfx, bm_box(0.10, 0.055, 0.05), (x, y0, palm_z), "frame_graphite", lk, bevel=0.01)
    part("palm_accent" + sfx, bm_box(0.102, 0.057, 0.008), (x, y0, palm_z + 0.012), "accent_orange", lk,
         bevel=0.003)
    part("palm_camera" + sfx, bm_cyl(0.007, 0.004, "Y", 24), (x, y0 - 0.0285, palm_z - 0.008), "lens_black", lk,
         bevel=0.001)
    rail_z = palm_z - 0.028
    part("finger_rail" + sfx, bm_box(0.09, 0.02, 0.006), (x, y0, rail_z), "joint_alu", lk, bevel=0.002)
    hand = lk
    # 平行两指夹爪 (移动副)
    fz = rail_z - 0.003
    for k, fs, lim in (("1", 1, C.FINGER_LIMITS["a"]), ("2", -1, C.FINGER_LIMITS["b"])):
        fx = x + fs * A["finger_dx"]
        flk = add_joint(f"finger_{k}{sfx}", hand, (fx, y0, fz), "prismatic", "X", lim, effort=40.0, velocity=0.05)
        part(f"finger_{k}{sfx}_body", bm_box(0.014, 0.03, 0.06), (fx, y0, fz - 0.03), "joint_alu", flk, bevel=0.004)
        part(f"finger_{k}{sfx}_pad", bm_box(0.004, 0.026, 0.04), (fx - fs * 0.009, y0, fz - 0.036), "rubber_black",
             flk, bevel=0.0015)


# ============================================================================ 构建机器人
add_root()
build_base()
build_wheels()
TORSO = build_body()
build_arm("L", TORSO)
build_arm("R", TORSO)
bpy.context.view_layer.update()


# ============================================================================ URDF 导出 (必须在静止位姿执行)
MASS = {  # 设计估算质量 (kg)
    "base_link": 38.0, "wheel": 1.6, "lift_link": 3.5, "waist_pitch_link": 9.0,
    "neck_yaw_link": 0.4, "neck_pitch_link": 1.6,
    "shoulder_pitch": 1.3, "shoulder_roll": 1.2, "shoulder_yaw": 1.5, "elbow": 1.1,
    "wrist_yaw": 0.5, "wrist_pitch": 0.35, "wrist_roll": 0.55, "finger": 0.05,
}


def link_mass(link):
    if link in MASS:
        return MASS[link]
    for key, m in MASS.items():
        if link.startswith(key):
            return m
    return 0.5


def link_meshes(link):
    return [o for o in LINKS[link]["obj"].children if o.type == "MESH"]


def link_bbox(link):
    pts = [o.matrix_world @ v.co for o in link_meshes(link) for v in o.data.vertices]
    if not pts:
        return Vector(LINKS[link]["world"]), Vector((0.01, 0.01, 0.01))
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return (lo + hi) / 2, hi - lo


def f3(v):
    return " ".join(f"{c:.5f}" for c in v)


def export_urdf():
    mesh_dir = os.path.join(OUT, "urdf", "meshes")
    name = C.ROBOT_NAME.lower().replace("-", "")
    xml = [f'<?xml version="1.0"?>', f'<!-- {C.ROBOT_FULL_NAME} : generated by build_robot.py -->',
           f'<robot name="{name}">',
           '  <material name="wdh_grey"><color rgba="0.8 0.8 0.82 1"/></material>']
    for link in LINKS:
        meshes = link_meshes(link)
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        xml.append(f'  <link name="{link}">')
        if meshes:
            bpy.context.view_layer.objects.active = meshes[0]
            bpy.ops.wm.stl_export(filepath=os.path.join(mesh_dir, f"{link}.stl"),
                                  export_selected_objects=True, apply_modifiers=True)
            org = f3(-LINKS[link]["world"])  # STL 为世界坐标, 平移回连杆坐标系
            geom = f'<geometry><mesh filename="meshes/{link}.stl"/></geometry>'
            xml.append(f'    <visual><origin xyz="{org}" rpy="0 0 0"/>{geom}<material name="wdh_grey"/></visual>')
            xml.append(f'    <collision><origin xyz="{org}" rpy="0 0 0"/>{geom}</collision>')
        m = link_mass(link)
        c, sz = link_bbox(link)
        a, b, h = sz
        ixx, iyy, izz = m / 12 * (b * b + h * h), m / 12 * (a * a + h * h), m / 12 * (a * a + b * b)
        xml.append(f'    <inertial><origin xyz="{f3(c - LINKS[link]["world"])}" rpy="0 0 0"/>'
                   f'<mass value="{m:.3f}"/>'
                   f'<inertia ixx="{ixx:.6f}" ixy="0" ixz="0" iyy="{iyy:.6f}" iyz="0" izz="{izz:.6f}"/></inertial>')
        xml.append("  </link>")
    for jn, j in JOINTS.items():
        xml.append(f'  <joint name="{jn}" type="{j["type"]}">')
        xml.append(f'    <parent link="{j["parent"]}"/><child link="{j["link"]}"/>')
        xml.append(f'    <origin xyz="{f3(j["rest"])}" rpy="0 0 0"/><axis xyz="{AXIS_VEC[j["axis"]]}"/>')
        if j["type"] == "continuous":
            xml.append(f'    <limit effort="{j["effort"]}" velocity="{j["velocity"]}"/>')
        else:
            lo, hi = j["limits"]
            if j["type"] == "revolute":
                lo, hi = rad(lo), rad(hi)
            xml.append(f'    <limit lower="{lo:.5f}" upper="{hi:.5f}" effort="{j["effort"]}" '
                       f'velocity="{j["velocity"]}"/>')
        xml.append("  </joint>")
    xml.append("</robot>")
    path = os.path.join(OUT, "urdf", f"{name}.urdf")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(xml) + "\n")
    return path


URDF_PATH = export_urdf()
bpy.ops.object.select_all(action="DESELECT")


# ============================================================================ 姿态 / 动画
def set_joint(name, value):
    j = JOINTS[name]
    ob = LINKS[j["link"]]["obj"]
    i = AXIS_IDX[j["axis"]]
    if j["limits"]:
        value = max(j["limits"][0], min(j["limits"][1], value))
    if j["type"] == "prismatic":
        loc = ob.location.copy()
        loc[i] = j["rest"][i] + value
        ob.location = loc
        return ob, "location", i
    rot = ob.rotation_euler.copy()
    rot[i] = rad(value)
    ob.rotation_euler = rot
    return ob, "rotation_euler", i


def expand_pose(base, override=None):
    vals = {n: 0.0 for n in JOINTS}
    for k, v in base.items():
        if k in JOINTS:
            vals[k] = v
        elif k in C.ARM_LIMITS:
            vals[f"{k}_L"] = v
            vals[f"{k}_R"] = -v if C.ARM_LIMITS[k][0] in MIRROR_AXES else v
    vals.update(override or {})
    return vals


def apply_pose(vals, frame=None):
    for n, v in vals.items():
        ob, path, i = set_joint(n, v)
        if frame is not None:
            ob.keyframe_insert(path, index=i, frame=frame)


scene.render.fps = C.RENDER["fps"]
scene.frame_start, scene.frame_end = 1, C.RENDER["frame_end"]
for frame, over in C.DEMO_ANIMATION:
    apply_pose(expand_pose(C.POSE_READY, over), frame)
scene.frame_set(1)
bpy.context.view_layer.update()


# ============================================================================ 统计规格
def robot_bbox():
    pts = [o.matrix_world @ Vector(c) for o in ROBOT_COL.objects if o.type == "MESH" for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


lo, hi = robot_bbox()
dof = {"mobile_base (wheels)": 4, "lift": 1, "waist": 1, "neck": 2, "arms": 14, "grippers": 4}
spec = dict(
    name=C.ROBOT_NAME, full_name=C.ROBOT_FULL_NAME,
    # 契约 I9：仿真本体型号（WDH-1E 是工程设计线，见 ai_robot_blender）；底盘外廓含轮毂，门洞检查用
    model=C.ROBOT_MODEL,
    footprint_m=dict(width_x=round(2 * (C.WHEEL["x"] + C.WHEEL["width"] / 2), 3), depth_y=round(max(C.BASE["length"], 2 * (C.WHEEL["y"] + C.WHEEL["radius"])), 3)),
    overall_size_ready_pose_m=dict(width_x=round(hi.x - lo.x, 3), depth_y=round(hi.y - lo.y, 3),
                                   height_z=round(hi.z - lo.z, 3)),
    dof=dof, dof_total=sum(dof.values()),
    estimated_mass_kg=round(sum(link_mass(l) for l in LINKS), 1),
    mesh_objects=sum(1 for o in ROBOT_COL.objects if o.type == "MESH"),
    joints=[dict(name=n, type=j["type"], axis=j["axis"], parent=j["parent"], child=j["link"],
                 limits=j["limits"], limit_unit=("m" if j["type"] == "prismatic" else "deg"),
                 effort=j["effort"], velocity=j["velocity"]) for n, j in JOINTS.items()],
)
with open(os.path.join(OUT, "spec.json"), "w", encoding="utf-8") as fh:
    json.dump(spec, fh, indent=2, ensure_ascii=False)


# ============================================================================ 影棚 / 相机 / 渲染设置
def build_studio():
    # 无缝影棚背景 (地面 + 圆弧过渡 + 背墙)
    bm = bmesh.new()
    prof = [(-30.0, 0.0), (3.0, 0.0)]
    rb = 2.5
    for k in range(1, 13):
        a = math.pi / 2 * k / 12
        prof.append((3.0 + rb * math.sin(a), rb * (1 - math.cos(a))))
    prof.append((3.0 + rb, 20.0))
    rows = []
    for x in (-30.0, 30.0):
        rows.append([bm.verts.new((x, y, z)) for y, z in prof])
    for i in range(len(prof) - 1):
        bm.faces.new((rows[0][i], rows[1][i], rows[1][i + 1], rows[0][i + 1]))
    me = bpy.data.meshes.new("cyclorama")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    cyc = bpy.data.objects.new("cyclorama", me)
    STUDIO_COL.objects.link(cyc)
    me.materials.append(make_material("studio_floor", {"Base Color": (0.62, 0.64, 0.67, 1), "Roughness": 0.55}))

    world = bpy.data.worlds.new("studio_world")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.55, 0.58, 0.62, 1)
    bg.inputs["Strength"].default_value = 0.35

    target = bpy.data.objects.new("look_target", None)
    target.location = (0, 0, 0.8)
    STUDIO_COL.objects.link(target)

    def light(name, loc, energy, size, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy, ld.size, ld.color = energy, size, color
        ob = bpy.data.objects.new(name, ld)
        ob.location = loc
        STUDIO_COL.objects.link(ob)
        c = ob.constraints.new("TRACK_TO")
        c.target, c.track_axis, c.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"

    light("key_light", (2.6, -2.4, 3.2), 900, 2.0, (1.0, 0.97, 0.93))
    light("fill_light", (-3.0, -1.8, 1.8), 300, 3.0, (0.9, 0.95, 1.0))
    light("rim_light", (-0.8, 3.0, 3.0), 700, 1.5)
    light("front_low", (0.0, -3.5, 0.5), 150, 2.0)
    return target


def camera(name, loc, target, lens=50, ortho=None, rot=None):
    cd = bpy.data.cameras.new(name)
    if ortho:
        cd.type, cd.ortho_scale = "ORTHO", ortho
    else:
        cd.lens = lens
    cd.clip_end = 100
    ob = bpy.data.objects.new(name, cd)
    ob.location = loc
    STUDIO_COL.objects.link(ob)
    if rot is not None:
        ob.rotation_euler = rot
    else:
        c = ob.constraints.new("TRACK_TO")
        c.target, c.track_axis, c.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
    return ob


def setup_render():
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for t in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
            try:
                prefs.compute_device_type = t
            except TypeError:
                continue
            (getattr(prefs, "refresh_devices", None) or prefs.get_devices)()
            devs = [d for d in prefs.devices if d.type == t]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == t
                device = t
                break
    except Exception as exc:  # 无 GPU 时回退 CPU
        print("GPU setup skipped:", exc)
    cy.device = "GPU" if device != "CPU" else "CPU"
    cy.samples = 24 if PREVIEW else C.RENDER["samples"]
    cy.use_denoising = True
    cy.max_bounces = 8
    rx, ry = C.RENDER["resolution"]
    scene.render.resolution_x, scene.render.resolution_y = rx, ry
    scene.render.resolution_percentage = 50 if PREVIEW else 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    try:
        scene.view_settings.view_transform = "AgX"
    except TypeError:
        pass
    print(f"[render] device={device} samples={cy.samples}")


TARGET = build_studio()
CAMS = {
    "01_hero": camera("cam_hero", (2.3, -3.0, 1.45), TARGET, lens=50),
    "02_front": camera("cam_front", (0, -6, 0.82), TARGET, ortho=2.4),
    "03_side": camera("cam_side", (6, 0, 0.82), TARGET, ortho=2.4),
    "04_back": camera("cam_back", (-2.0, 3.0, 1.5), TARGET, lens=50),
    "05_top": camera("cam_top", (0, 0.05, 6), TARGET, ortho=1.5, rot=(0, 0, 0)),
}
# 正视/侧视相机对准整机中心
for k in ("02_front", "03_side"):
    CAMS[k].constraints.clear()
CAMS["02_front"].rotation_euler = (rad(90), 0, 0)
CAMS["03_side"].rotation_euler = (rad(90), 0, rad(90))
scene.camera = CAMS["01_hero"]
setup_render()

# ============================================================================ 保存 / 导出
BLEND_PATH = os.path.join(OUT, f"{C.ROBOT_NAME}.blend")
bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

bpy.ops.object.select_all(action="DESELECT")
for o in ROBOT_COL.objects:
    o.select_set(True)
GLB_PATH = os.path.join(OUT, "exports", f"{C.ROBOT_NAME}.glb")
bpy.ops.export_scene.gltf(filepath=GLB_PATH, export_format="GLB", use_selection=True,
                          export_apply=True, export_animations=True)
bpy.ops.object.select_all(action="DESELECT")

# ============================================================================ 渲染
if not NO_RENDER:
    shots = [(k, cam, 1) for k, cam in CAMS.items()]
    shots.append(("06_wave_pose", CAMS["01_hero"], 54))
    for key, cam, frame in shots:
        scene.frame_set(frame)
        scene.camera = cam
        scene.render.filepath = os.path.join(OUT, "renders", f"{key}.png")
        bpy.ops.render.render(write_still=True)
        print("[render] saved", scene.render.filepath)
    scene.frame_set(1)
    scene.camera = CAMS["01_hero"]

print("=" * 60)
print(json.dumps({k: spec[k] for k in ("overall_size_ready_pose_m", "dof_total", "estimated_mass_kg")},
                 ensure_ascii=False))
print("blend:", BLEND_PATH)
print("glb  :", GLB_PATH)
print("urdf :", URDF_PATH)
print("DONE")
