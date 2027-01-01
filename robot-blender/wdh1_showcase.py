"""
WDH-1 展示模块（R13–R22，方案见 iterations/R13_*.md 起）。

所有函数在工程导出（BOM / 干涉 / URDF / GLB）之后调用；临时物体放在 Scene 集合，
渲染后删除，不进 .blend / BOM。函数签名统一为 fn(g, out_dir) → 路径或路径列表，
g 为 build_robot 的 globals()。
"""
import math
import os
import random
import re
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix, Vector

import wdh1_eng as eng
import wdh1_visual as visual

TMP_COLL = "Scene"
ROBOT_COLLS = {"Shell", "Structure", "Actuators", "Electronics", "Sensors", "Cables",
               "Labels"}
ARM_J = ["J1_shoulder_pitch", "J2_shoulder_roll", "J3_upperarm_yaw", "J4_elbow",
         "J5_forearm_yaw", "J6_wrist_pitch", "J7_wrist_roll"]


def parse_args(args):
    def val(flag, default):
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                return args[i + 1]
        return default
    return dict(livery=val("--livery", None))


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
class Temp:
    """临时物体登记，clear() 时按名称删除（名称比引用安全）。"""

    def __init__(self):
        self.names = []

    def add(self, ob):
        self.names.append(ob.name)
        return ob

    def clear(self):
        for n in reversed(self.names):
            ob = bpy.data.objects.get(n)
            if ob is not None:
                bpy.data.objects.remove(ob, do_unlink=True)
        self.names.clear()


CJK_PATHS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
)
_FONT = {}


def cjk_font():
    if "f" not in _FONT:
        _FONT["f"] = None
        for p in CJK_PATHS:
            if os.path.exists(p):
                try:
                    _FONT["f"] = bpy.data.fonts.load(p, check_existing=True)
                    break
                except RuntimeError:
                    continue
    return _FONT["f"]


def tr(en, zh):
    return zh if cjk_font() else en


def emat(B, key, col, strength=3.0):
    """发光材质（标注、尺寸线、图例），不受场景灯光影响。"""
    if key not in B.MAT:
        B.MAT[key] = B.make_mat(key, col, 0.0, 0.5, 1.0, strength)
    return key


def cmat(B, key, col, alpha=1.0):
    """着色覆盖用的普通材质。"""
    if key not in B.MAT:
        B.MAT[key] = B.make_mat(key, col, 0.1, 0.45, alpha)
    return B.MAT[key]


def text(tmp, B, name, body, size, matkey, parent=None, loc=(0, 0, 0), align="CENTER"):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.size = size
    cu.align_x = align
    cu.align_y = "CENTER"
    f = cjk_font()
    if f:
        cu.font = f
    cu.materials.append(B.MAT[matkey])
    ob = bpy.data.objects.new(name, cu)
    bpy.data.collections[TMP_COLL].objects.link(ob)
    ob.parent = parent
    ob.location = loc
    return tmp.add(ob)


def wbox(ob):
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    mn = Vector([min(p[i] for p in pts) for i in range(3)])
    mx = Vector([max(p[i] for p in pts) for i in range(3)])
    return mn, mx


def robot_objects():
    out = []
    for o in bpy.data.objects:
        if o.type not in {"MESH", "CURVE", "FONT"} or not o.users_collection:
            continue
        if o.users_collection[0].name in ROBOT_COLLS and not o.hide_render:
            out.append(o)
    return out


def robot_bbox():
    mn = Vector((1e9, 1e9, 1e9))
    mx = -mn
    for o in robot_objects():
        a, b = wbox(o)
        for i in range(3):
            mn[i], mx[i] = min(mn[i], a[i]), max(mx[i], b[i])
    return mn, mx


def cam_half(cam, D=1.0):
    """相机前 D 处可见半宽 / 半高（sensor_fit AUTO，横幅）。"""
    sc = bpy.context.scene
    rx, ry = sc.render.resolution_x, sc.render.resolution_y
    if cam.data.type == "ORTHO":
        hw = cam.data.ortho_scale / 2
    else:
        hw = D * cam.data.sensor_width / 2 / cam.data.lens
    return hw, hw * ry / rx


def cam_axes(cam):
    bpy.context.view_layer.update()
    M = cam.matrix_world
    return (M.col[0].xyz.normalized(), M.col[1].xyz.normalized(),
            M.col[2].xyz.normalized())


def new_cam(tmp, name, loc, target, lens=40, dof=False, fstop=8.0):
    cam = tmp.add(visual._camera(name, Vector(loc), Vector(target), lens, fstop))
    cam.data.dof.use_dof = dof
    return cam


def _target():
    t = bpy.data.objects.get("CameraTarget")
    return t.location.copy() if t else Vector((0.05, 0, 0.9))


def _as_list(r):
    return r if isinstance(r, list) else ([r] if r else [])


def legend(tmp, B, cam, entries, title=None):
    """图例：相机前 1 m 平面左上角。entries: [(文字, (r,g,b) 或 None)]"""
    tk = emat(B, "sc_legend_txt", (0.95, 0.95, 0.95), 3.0)
    hw, hh = cam_half(cam, 1.0)
    x0, y = -hw * 0.94, hh * 0.86
    s = hh * 0.042
    if title:
        text(tmp, B, "sc_legend_title", title, s * 1.25, tk, cam, (x0, y, -1.0), "LEFT")
        y -= s * 2.0
    for i, (label, col) in enumerate(entries):
        tx = x0
        if col is not None:
            k = emat(B, "sc_legend_%.2f_%.2f_%.2f" % tuple(col), col, 2.5)
            tmp.add(B.Part(f"sc_legend_sq{i}", B.MAT[k], cam, coll=TMP_COLL)
                    .box((s * 0.9, s * 0.9, 0.0005), loc=(x0 + s * 0.45, y, -1.0)).done())
            tx = x0 + s * 1.4
        text(tmp, B, f"sc_legend_t{i}", label, s, tk, cam, (tx, y, -1.0), "LEFT")
        y -= s * 1.6


# ===========================================================================
# R13 标注图
# ===========================================================================
CALLOUTS = (
    ("lidar_0_body", "Safety LiDAR  PL d", "安全激光扫描仪 PL d"),
    ("swerve_FR_tire", "Swerve drive x4", "舵轮模组 ×4"),
    ("diff_R_tire", "Differential drive", "差速驱动轮"),
    ("mecanum_FR_rollers", "Mecanum wheels x4", "麦克纳姆轮 ×4"),
    ("leg_knee_act_housing", "Folding leg  3 x WJ-130", "折叠腿 3 × WJ-130"),
    ("arm_R_hand_body", "Parallel gripper  80 mm", "平行夹爪 行程 80 mm"),
    ("bumper", "Safety bumper", "安全触边"),
    ("base_depth_cam", "Front RGB-D camera", "前向深度相机"),
    ("battery_lid", "48 V 2.3 kWh battery", "48 V 2.3 kWh 电池包"),
    ("lift_cover", "Lift column  250 mm stroke", "升降立柱 行程 250 mm"),
    ("waist_bellows", "Waist yaw + pitch", "腰部偏航 + 俯仰"),
    ("compute_module", "Edge compute module", "边缘计算模组"),
    ("hmi_touchscreen", "7 in touch screen", "7 英寸触摸屏"),
    ("arm_R_J1_housing", "WJ-100 joint module", "WJ-100 一体化关节"),
    ("arm_R_J4_housing", "7-DoF arm", "7 自由度手臂"),
    ("arm_R_hand_ft_cover", "6-axis F/T sensor", "六维力 / 力矩传感器"),
    ("arm_R_hand_palm_shell", "Dexterous hand  6 DoF", "灵巧手 6 主动自由度"),
    ("stereo_cam_bar", "Stereo + depth head", "双目 + 深度相机"),
    ("torso_estop_button", "Upper-body E-stop", "上身急停"),
)


def render_callouts(g, out_dir):
    B = SimpleNamespace(**g)
    tmp = Temp()
    lk = emat(B, "sc_callout", (0.95, 0.95, 0.95), 3.0)
    dk = emat(B, "sc_callout_dot", (1.0, 0.45, 0.1), 6.0)
    t = _target()
    cam = new_cam(tmp, "sc_callout_cam", t + Vector((3.6, -2.8, 0.55)), t, 40)
    bpy.context.view_layer.update()
    M = cam.matrix_world.copy()
    Mi = M.inverted()
    D = 1.0
    hw, hh = cam_half(cam, D)
    items = []
    for name, en, zh in CALLOUTS:
        ob = bpy.data.objects.get(name)
        if ob is None:
            continue
        mn, mx = wbox(ob)
        p = (mn + mx) / 2
        c = Mi @ p
        if c.z > -0.1:
            continue
        items.append((c.x * D / -c.z, c.y * D / -c.z, p, tr(en, zh)))
    for side in (-1, 1):
        grp = sorted([i for i in items if (i[0] >= 0) == (side > 0)], key=lambda i: -i[1])
        n = len(grp)
        for k, (u, v, p, body) in enumerate(grp):
            ly = hh * 0.8 - k * (1.6 * hh / (n - 1)) if n > 1 else v
            lx = side * hw * 0.62
            elbow = M @ Vector((lx - side * hw * 0.05, ly, -D))
            end = M @ Vector((lx, ly, -D))
            tmp.add(B.polyline(f"sc_co_line_{side}_{k}", None, [p, elbow, end], 0.0008,
                               lk, coll=TMP_COLL))
            tmp.add(B.Part(f"sc_co_dot_{side}_{k}", B.MAT[dk], None, coll=TMP_COLL)
                    .sph(0.012, loc=tuple(p), seg=12).done())
            text(tmp, B, f"sc_co_txt_{side}_{k}", body, hh * 0.045, lk, cam,
                 (lx + side * hw * 0.012, ly, -D), "LEFT" if side > 0 else "RIGHT")
    text(tmp, B, "sc_co_title", tr("WDH-1  Wheeled Dual-Arm Humanoid", "WDH-1 轮式双臂人形机器人"),
         hh * 0.06, lk, cam, (-hw * 0.94, -hh * 0.9, -D), "LEFT")
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_callouts.png"))
    tmp.clear()
    return p


# ===========================================================================
# R14 尺寸标注图
# ===========================================================================
class Overlay:
    """相机局部 2D 绘图层（正交相机，z = Z 平面）。坐标单位为世界米。"""
    Z = -0.5

    def __init__(self, tmp, B, cam, scale):
        self.tmp, self.B, self.cam, self.s = tmp, B, cam, scale
        self.k = emat(B, "sc_dim", (0.95, 0.95, 0.95), 3.0)
        self.n = 0
        bpy.context.view_layer.update()
        self.Mi = cam.matrix_world.inverted()

    def uv(self, p):
        q = self.Mi @ Vector(p)
        return q.x, q.y

    def _id(self):
        self.n += 1
        return f"sc_ov_{self.n}"

    def line(self, pts, r=None):
        r = r or self.s * 0.0009
        self.tmp.add(self.B.polyline(self._id(), self.cam,
                                     [(x, y, self.Z) for x, y in pts], r, self.k,
                                     coll=TMP_COLL))

    def arrow(self, x, y, ax):
        a = self.s * 0.012
        dx, dy = {"X": (1, 0), "-X": (-1, 0), "Y": (0, 1), "-Y": (0, -1)}[ax]
        self.tmp.add(self.B.Part(self._id(), self.B.MAT[self.k], self.cam, coll=TMP_COLL)
                     .cone(a * 0.35, 0.0, a, loc=(x - dx * a / 2, y - dy * a / 2, self.Z),
                           axis=ax, seg=12).done())

    def label(self, x, y, body, size=None):
        text(self.tmp, self.B, self._id(), body, size or self.s * 0.022, self.k, self.cam,
             (x, y, self.Z))

    def hdim(self, x0, x1, y_ref, y, body=None):
        """水平尺寸：x0–x1，尺寸界线从 y_ref 引到 y。"""
        e = self.s * 0.01 * (1 if y > y_ref else -1)
        self.line([(x0, y_ref), (x0, y + e)])
        self.line([(x1, y_ref), (x1, y + e)])
        self.line([(x0, y), (x1, y)])
        self.arrow(x0, y, "-X")
        self.arrow(x1, y, "X")
        self.label((x0 + x1) / 2, y + self.s * 0.018 * (1 if y > y_ref else -1),
                   body or f"{abs(x1 - x0) * 1000:.0f}")

    def vdim(self, y0, y1, x_ref, x, body=None):
        e = self.s * 0.01 * (1 if x > x_ref else -1)
        self.line([(x_ref, y0), (x + e, y0)])
        self.line([(x_ref, y1), (x + e, y1)])
        self.line([(x, y0), (x, y1)])
        self.arrow(x, y0, "-Y")
        self.arrow(x, y1, "Y")
        ob = text(self.tmp, self.B, self._id(), body or f"{abs(y1 - y0) * 1000:.0f}",
                  self.s * 0.022, self.k, self.cam,
                  (x + self.s * 0.022 * (1 if x > x_ref else -1), (y0 + y1) / 2, self.Z))
        ob.rotation_euler = (0, 0, math.radians(90))


def _ortho_cam(tmp, name, loc, target, scale):
    cam = new_cam(tmp, name, loc, target, 50)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = scale
    cam.data.clip_end = 50
    return cam


def _local_bbox(ov):
    xs, ys = [], []
    for o in robot_objects():
        for c in o.bound_box:
            u, v = ov.uv(o.matrix_world @ Vector(c))
            xs.append(u)
            ys.append(v)
    return min(xs), max(xs), min(ys), max(ys)


def _plain_world():
    """纯色背景（返回恢复函数）。"""
    w = bpy.context.scene.world
    bg = w.node_tree.nodes.get("Background") if w and w.node_tree else None
    if bg is None:
        return lambda: None
    old = tuple(bg.inputs[0].default_value)
    bg.inputs[0].default_value = (0.012, 0.014, 0.02, 1.0)
    return lambda: setattr(bg.inputs[0], "default_value", old)


def render_dims(g, out_dir):
    B = SimpleNamespace(**g)
    out = []
    mn, mx = robot_bbox()
    c = (mn + mx) / 2
    S = max(mx - mn) * 1.45
    restore = _plain_world()
    for view in ("front", "side"):
        tmp = Temp()
        if view == "front":
            cam = _ortho_cam(tmp, "sc_dim_cam_f", (c.x + 6, c.y, c.z), c, S)
        else:
            cam = _ortho_cam(tmp, "sc_dim_cam_s", (c.x, c.y - 6, c.z), c, S)
        ov = Overlay(tmp, B, cam, S)
        x0, x1, y0, y1 = _local_bbox(ov)
        _, fy = ov.uv((c.x, c.y, 0.0))            # 地面
        gap = S * 0.05
        ov.line([(x0 - gap, fy), (x1 + gap, fy)], S * 0.0006)
        ov.hdim(x0, x1, y0, y0 - gap * 1.2)       # 总宽 / 总长
        ov.vdim(fy, y1, x1, x1 + gap * 1.3)       # 总高
        if view == "front":
            l_ = bpy.data.objects.get("arm_L_J1_shoulder_pitch")
            r_ = bpy.data.objects.get("arm_R_J1_shoulder_pitch")
            if l_ and r_:
                (a, ay), (b, _) = ov.uv(l_.matrix_world.translation), \
                    ov.uv(r_.matrix_world.translation)
                ov.hdim(min(a, b), max(a, b), ay, y1 + gap * 0.9,
                        tr("SHOULDER ", "肩宽 ") + f"{abs(a - b) * 1000:.0f}")
        else:
            bx0, _ = ov.uv((-B.BASE_L / 2, 0, 0))
            bx1, _ = ov.uv((B.BASE_L / 2, 0, 0))
            ov.hdim(min(bx0, bx1), max(bx0, bx1), fy, y0 - gap * 2.4,
                    tr("BASE ", "底盘 ") + f"{B.BASE_L * 1000:.0f}")
            sh = bpy.data.objects.get("arm_L_shoulder")
            if sh:
                _, sy = ov.uv(sh.matrix_world.translation)
                ov.vdim(fy, sy, x0, x0 - gap * 1.3,
                        tr("SHOULDER ", "肩高 ") + f"{(sy - fy) * 1000:.0f}")
            _, dy = ov.uv((0, 0, B.DECK_TOP))
            ov.vdim(fy, dy, x0, x0 - gap * 2.6,
                    tr("DECK ", "甲板 ") + f"{(dy - fy) * 1000:.0f}")
        ov.label(0, S / 2 * 0.62, tr("WDH-1  %s VIEW  (mm)" % view.upper(),
                                     "WDH-1  %s  (mm)" % ("前视" if view == "front" else "侧视")),
                 S * 0.028)
        with visual.env_hidden():
            p = visual._render_still(cam, os.path.join(out_dir, f"WDH1_dims_{view}.png"))
        out += [p] if p else []
        tmp.clear()
    restore()
    return out


# ===========================================================================
# R15 手臂工作空间
# ===========================================================================
def _joint_axis(jn):
    r = eng.joint_rule(jn)
    return "XYZ".index(r[2]), r[3], r[4]


class PoseSaver:
    """保存 / 恢复一组关节的旋转与位置。"""

    def __init__(self, names):
        self.obs = [bpy.data.objects[n] for n in names if n in bpy.data.objects]
        self.rot = [o.rotation_euler.copy() for o in self.obs]
        self.loc = [o.location.copy() for o in self.obs]

    def restore(self):
        for o, r, l_ in zip(self.obs, self.rot, self.loc):
            o.rotation_euler, o.location = r, l_
        bpy.context.view_layer.update()


def _point_cloud(tmp, B, name, pts, col, radius=0.012):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in pts], [], [])
    ob = tmp.add(bpy.data.objects.new(name, me))
    bpy.data.collections[TMP_COLL].objects.link(ob)
    k = emat(B, name + "_mat", col, 1.6)
    me.materials.append(B.MAT[k])
    try:
        ng = bpy.data.node_groups.new(name + "_gn", "GeometryNodeTree")
        if hasattr(ng, "interface"):
            ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
            ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        else:
            ng.inputs.new("NodeSocketGeometry", "Geometry")
            ng.outputs.new("NodeSocketGeometry", "Geometry")
        n = ng.nodes
        gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
        ip = n.new("GeometryNodeInstanceOnPoints")
        sp = n.new("GeometryNodeMeshIcoSphere")
        sp.inputs["Radius"].default_value = radius
        sp.inputs["Subdivisions"].default_value = 1
        sm = n.new("GeometryNodeSetMaterial")
        sm.inputs["Material"].default_value = B.MAT[k]
        rl = n.new("GeometryNodeRealizeInstances")
        L = ng.links
        L.new(gi.outputs[0], ip.inputs["Points"])
        L.new(sp.outputs["Mesh"], ip.inputs["Instance"])
        L.new(ip.outputs["Instances"], rl.inputs[0])
        L.new(rl.outputs[0], sm.inputs["Geometry"])
        L.new(sm.outputs["Geometry"], go.inputs[0])
        md = ob.modifiers.new("Spheres", "NODES")
        md.node_group = ng
    except Exception as e:     # noqa: BLE001
        print(f"[WDH-1] 几何节点不可用，点云退化为顶点: {e}")
    return ob


def sample_workspace(side, n=1600, lifts=(-0.09, 0.0, 0.16), seed=3):
    rng = random.Random(seed)
    jn = [f"arm_{side}_{j}" for j in ARM_J]
    saver = PoseSaver(jn + ["lift"])
    lift = bpy.data.objects.get("lift")
    z0 = float(lift.get("wdh_zero", 0.2)) if lift else 0.0
    j7 = bpy.data.objects[jn[6]]
    per = max(1, n // len(lifts))
    pts = []
    for lz in lifts:
        if lift:
            lift.location.z = z0 + lz
        for _ in range(per):
            for k in range(7):
                o = bpy.data.objects[jn[k]]
                ai, lo, hi = _joint_axis(jn[k])
                r = list(o.rotation_euler)
                r[ai] = math.radians(rng.uniform(lo, hi)) if k < 4 else 0.0
                o.rotation_euler = r
            bpy.context.view_layer.update()
            pts.append(tuple(j7.matrix_world.translation))
    saver.restore()
    return np.array(pts)


def render_workspace(g, out_dir):
    B = SimpleNamespace(**g)
    tmp = Temp()
    cols = {"L": (0.15, 0.55, 1.0), "R": (1.0, 0.45, 0.1)}
    stats = []
    n = 120 if getattr(B, "SMOKE", False) else 1600
    for side in ("L", "R"):
        P = sample_workspace(side, n=n)
        _point_cloud(tmp, B, f"sc_ws_{side}", P, cols[side])
        reach = np.linalg.norm(P[:, :2] - np.array([0.0, 0.0]), axis=1)
        stats.append((side, P[:, 2].min(), P[:, 2].max(), P[:, 0].max(), reach.max(),
                      np.abs(P[:, 1]).min()))
    t = _target()
    cam = new_cam(tmp, "sc_ws_cam", t + Vector((3.2, -3.4, 1.2)), t + Vector((0.2, 0, 0.2)),
                  35)
    legend(tmp, B, cam, [(tr("Left arm wrist centre", "左臂腕部中心"), cols["L"]),
                         (tr("Right arm wrist centre", "右臂腕部中心"), cols["R"]),
                         (tr("J1–J4 sampled within limits, 3 lift heights",
                             "J1–J4 限位内采样，升降 3 档"), None)],
           tr("Arm workspace", "手臂工作空间"))
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_workspace.png"))
    tmp.clear()
    with open(os.path.join(out_dir, "WDH1_workspace.csv"), "w", encoding="utf-8-sig") as f:
        f.write("手臂,最低点z(m),最高点z(m),最大前伸x(m),最大水平半径(m),距中面最近|y|(m)\n")
        for s in stats:
            f.write(",".join([s[0]] + [f"{v:.3f}" for v in s[1:]]) + "\n")
    return p


# ===========================================================================
# R16 系统着色图 / 线束图
# ===========================================================================
SUB_COL = {
    "CHS": (0.55, 0.57, 0.60), "WHL": (0.95, 0.75, 0.10), "BAT": (0.20, 0.75, 0.35),
    "LFT": (0.10, 0.65, 0.85), "TRS": (0.35, 0.40, 0.95), "ARM": (0.95, 0.45, 0.10),
    "ACT": (0.85, 0.15, 0.20), "HND": (0.90, 0.35, 0.75), "HED": (0.15, 0.85, 0.80),
    "HRN": (1.00, 1.00, 1.00),
}


class MatSwap:
    """临时替换材质槽，restore() 按物体名恢复。"""

    def __init__(self):
        self.saved = {}

    def set(self, ob, mat):
        if not getattr(ob.data, "materials", None):
            return
        if ob.name not in self.saved:
            self.saved[ob.name] = [s.material for s in ob.material_slots]
        for s in ob.material_slots:
            s.material = mat

    def restore(self):
        for n, mats in self.saved.items():
            ob = bpy.data.objects.get(n)
            if ob:
                for s, m in zip(ob.material_slots, mats):
                    s.material = m
        self.saved.clear()


class HideSet:
    def __init__(self):
        self.saved = {}

    def hide(self, ob, v=True):
        self.saved.setdefault(ob.name, ob.hide_render)
        ob.hide_render = v

    def restore(self):
        for n, v in self.saved.items():
            ob = bpy.data.objects.get(n)
            if ob:
                ob.hide_render = v
        self.saved.clear()


def _sub_of(ob):
    if ob.get("wdh_act"):
        return "ACT"
    grp = ob.get("wdh_group")
    return eng.subsystem(str(grp) if grp else eng.normalize(ob.name))[0]


def _sys_cam(tmp):
    t = _target()
    return new_cam(tmp, "sc_sys_cam", t + Vector((3.4, -2.9, 0.9)), t, 40)


def render_systems(g, out_dir):
    B = SimpleNamespace(**g)
    tmp, sw, hs = Temp(), MatSwap(), HideSet()
    mats = {k: cmat(B, f"sc_sub_{k}", c) for k, c in SUB_COL.items()}
    shell_m = {k: cmat(B, f"sc_sub_{k}_shell", c, 0.12) for k, c in SUB_COL.items()}
    for ob in robot_objects():
        k = _sub_of(ob)
        if k not in mats:
            continue
        sw.set(ob, shell_m[k] if ob.users_collection[0].name == "Shell" else mats[k])
    labels = dict((c, l) for _, c, l in eng.SUBSYSTEMS)
    s = {}
    try:
        import json
        with open(os.path.join(out_dir, "WDH1_summary.json"), encoding="utf-8") as f:
            s = json.load(f).get("subsystem_mass_kg", {})
    except (OSError, ValueError):
        pass
    ent = []
    for k in SUB_COL:
        m = next((v for n, v in s.items() if n.startswith(k + " ")), None)
        if m is None and k != "HRN":
            continue
        ent.append((f"{k}  {labels.get(k, '')}" + (f"  {m:.1f} kg" if m else ""), SUB_COL[k]))
    cam = _sys_cam(tmp)
    legend(tmp, B, cam, ent, tr("Subsystems", "子系统"))
    out = []
    with visual.env_hidden():
        p = visual._render_still(cam, os.path.join(out_dir, "WDH1_systems.png"))
    out += [p] if p else []
    sw.restore()
    tmp.clear()

    # 线束图
    cam = _sys_cam(tmp)
    grey = cmat(B, "sc_ghost", (0.12, 0.12, 0.13), 1.0)
    cab = {"cable_red": emat(B, "sc_h_red", (1.0, 0.1, 0.05), 4.0),
           "cable_orange": emat(B, "sc_h_org", (1.0, 0.5, 0.05), 4.0),
           "cable_yellow": emat(B, "sc_h_yel", (1.0, 0.9, 0.1), 4.0)}
    other = emat(B, "sc_h_wht", (0.9, 0.95, 1.0), 2.5)
    for ob in robot_objects():
        cn = ob.users_collection[0].name
        if cn == "Shell" or cn == "Labels":
            hs.hide(ob)
        elif cn == "Cables":
            mk = eng._mat_key(ob)
            sw.set(ob, B.MAT[cab.get(mk, other)])
        else:
            sw.set(ob, grey)
    legend(tmp, B, cam, [(tr("Power", "动力"), (1.0, 0.1, 0.05)),
                         (tr("CAN / signal / EtherCAT", "CAN / 信号 / EtherCAT"),
                          (1.0, 0.5, 0.05)),
                         (tr("Safety loop", "安全回路"), (1.0, 0.9, 0.1)),
                         (tr("Other / connectors", "其它 / 接插件"), (0.9, 0.95, 1.0))],
           tr("Harness routing", "线束走向"))
    with visual.env_hidden():
        p = visual._render_still(cam, os.path.join(out_dir, "WDH1_harness.png"))
    out += [p] if p else []
    sw.restore()
    hs.restore()
    tmp.clear()
    return out


# ===========================================================================
# R17 重心与静稳定性
# ===========================================================================
PAYLOAD = 3.0      # kg / 每只手
STAB_EXTRA = {
    "前伸弯腰": {"waist_pitch": 30, "arm_L": [-90, 5, 0, 0, 0, 0, 0],
             "arm_R": [-90, -5, 0, 0, 0, 0, 0]},
    "侧伸": {"waist_yaw": 90, "arm_L": [-90, 5, 0, 0, 0, 0, 0],
           "arm_R": [-90, -5, 0, 0, 0, 0, 0], "lift": 0.16},
}


def _support_polygon():
    """R48：收集所有接地轮（舵轮 / 差速 / 万向 / 麦轮）轮心投影，取凸包（逆时针）。"""
    pts = []
    for o in bpy.data.objects:
        if re.match(r"^(swerve_\w+|diff_[LR]|caster_\w+|mecanum_\w+)_wheel$", o.name):
            p = o.matrix_world.translation
            pts.append((p.x, p.y))
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def _margin(poly, p):
    """点到凸多边形边的有符号最小距离（内正外负）。poly 逆时针。"""
    best = 1e9
    inside = True
    n = len(poly)
    for i in range(n):
        a, b = np.array(poly[i]), np.array(poly[(i + 1) % n])
        e = b - a
        nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)     # 外法线
        d = -np.dot(np.array(p) - a, nrm)
        inside &= d >= 0
        best = min(best, d)
    return best


def _cog(recs):
    m = sum(r["mass"] for r in recs)
    c = sum(r["mass"] * r["center"] for r in recs) / m
    for side in ("L", "R"):
        h = bpy.data.objects.get(f"arm_{side}_hand")
        if h:
            hp = np.array(h.matrix_world @ Vector((0, 0, -0.07)))
            c = (c * m + hp * PAYLOAD) / (m + PAYLOAD)
            m += PAYLOAD
    return c, m


def stability(g):
    B = SimpleNamespace(**g)
    poly = _support_polygon()
    poses = dict(B.CHECK_POSES)
    poses.update(STAB_EXTRA)
    rows = []
    for name, over in poses.items():
        B.set_pose(over)
        c, m = _cog(eng.collect())
        mg = _margin(poly, (c[0], c[1]))
        rows.append((name, c, m, mg, math.degrees(math.atan2(mg, c[2]))))
    B.set_pose({})
    return poly, rows


def render_stability(g, out_dir):
    B = SimpleNamespace(**g)
    poly, rows = stability(g)
    with open(os.path.join(out_dir, "WDH1_stability.csv"), "w", encoding="utf-8-sig") as f:
        f.write(f"姿态,重心x(m),重心y(m),重心z(m),质量(kg 含负载 {2 * PAYLOAD:.0f}),"
                "稳定裕度(mm),倾覆角(deg)\n")
        for n, c, m, mg, ang in rows:
            f.write(f"{n},{c[0]:.4f},{c[1]:.4f},{c[2]:.4f},{m:.2f},{mg * 1000:.1f},{ang:.1f}\n")
    tmp = Temp()
    zc = robot_bbox()[1].z + 0.05     # 顶视正交：标记放在机器人上方，投影不变，不被遮挡
    gk = emat(B, "sc_st_poly", (0.2, 1.0, 0.4), 4.0)
    tmp.add(B.polyline("sc_st_poly", None, [(x, y, zc) for x, y in poly + poly[:1]],
                       0.004, gk, coll=TMP_COLL))
    ck = {"g": emat(B, "sc_st_g", (0.2, 1.0, 0.3), 5.0),
          "y": emat(B, "sc_st_y", (1.0, 0.85, 0.1), 5.0),
          "r": emat(B, "sc_st_r", (1.0, 0.15, 0.1), 5.0)}
    cam = _ortho_cam(tmp, "sc_st_cam", (0.0, 0.0, 6.0), (0.0, 0.0, 0.0), 1.6)
    cam.rotation_euler = (0, 0, math.radians(-90))     # 画面上方 = 机器人 +X（前）
    wk = emat(B, "sc_legend_txt", (0.95, 0.95, 0.95), 3.0)
    ent = []
    for i, (n, c, m, mg, ang) in enumerate(rows):
        key = "g" if mg > 0.1 else ("y" if mg > 0.05 else "r")
        tmp.add(B.Part(f"sc_st_pt{i}", B.MAT[ck[key]], None, coll=TMP_COLL)
                .cyl(0.012, 0.004, loc=(c[0], c[1], zc + 0.003), seg=24).done())
        t = text(tmp, B, f"sc_st_n{i}", str(i + 1), 0.022, wk, None,
                 (c[0] + 0.02, c[1] + 0.02, zc + 0.01))
        t.rotation_euler = (0, 0, math.radians(-90))       # 与相机同向，正读
        ent.append((f"{i + 1}. {n}  {mg * 1000:.0f} mm  {ang:.1f}°",
                    {"g": (0.2, 1.0, 0.3), "y": (1.0, 0.85, 0.1), "r": (1.0, 0.15, 0.1)}[key]))
    legend(tmp, B, cam, ent, tr("CoG projection / stability margin (+%.0f kg per hand)"
                                % PAYLOAD, "重心投影 / 稳定裕度（每手 +%.0f kg）" % PAYLOAD))
    with visual.env_hidden():
        p = visual._render_still(cam, os.path.join(out_dir, "WDH1_stability.png"))
    tmp.clear()
    return p


# ===========================================================================
# R18 涂装方案
# ===========================================================================
LIVERIES = {  # 材质键 -> (颜色, 金属度, 粗糙度)；"accent" 为发光点缀色
    "classic": {},
    "graphite": {"shell": ((0.08, 0.08, 0.09), 0.0, 0.45),
                 "shell_metal": ((0.05, 0.05, 0.06), 0.8, 0.35),
                 "alu": ((0.10, 0.10, 0.11), 0.9, 0.35),
                 "accent": (1.0, 0.45, 0.05)},
    "industrial": {"shell": ((0.95, 0.72, 0.05), 0.0, 0.4),
                   "shell_metal": ((0.18, 0.18, 0.2), 0.8, 0.35),
                   "alu": ((0.25, 0.25, 0.27), 0.9, 0.35),
                   "accent": (0.95, 0.95, 1.0)},
    "medical": {"shell": ((0.92, 0.95, 0.96), 0.0, 0.25),
                "shell_metal": ((0.55, 0.78, 0.82), 0.6, 0.25),
                "alu": ((0.9, 0.91, 0.93), 1.0, 0.18),
                "accent": (0.1, 0.9, 0.75)},
    "stealth": {"shell": ((0.025, 0.025, 0.028), 0.0, 0.6),
                "shell_metal": ((0.2, 0.21, 0.23), 0.9, 0.4),
                "alu": ((0.22, 0.23, 0.25), 0.9, 0.4),
                "accent": (1.0, 0.08, 0.05)},
}
ACCENT_MATS = ("led_blue",)


def _snap(m):
    b = visual._bsdf(m)
    if b is None:
        return None
    keys = [k for k in ("Base Color", "Metallic", "Roughness", "Emission Color", "Emission")
            if k in b.inputs]
    links = {k: [l_.from_socket for l_ in b.inputs[k].links] for k in keys}
    vals = {k: (tuple(b.inputs[k].default_value) if hasattr(b.inputs[k].default_value,
                                                             "__len__")
                else b.inputs[k].default_value) for k in keys}
    return vals, links, tuple(m.diffuse_color)


def _unlink(nt, sock):
    for l_ in list(sock.links):
        nt.links.remove(l_)


class Livery:
    def __init__(self, MAT):
        self.MAT = MAT
        self.saved = {}

    def apply(self, name):
        spec = LIVERIES.get(name, {})
        for k, v in spec.items():
            if k == "accent":
                for ak in ACCENT_MATS:
                    self._set(ak, v, None, None, emit=True)
            else:
                self._set(k, *v)

    def _set(self, key, col, metal, rough, emit=False):
        m = self.MAT.get(key)
        b = visual._bsdf(m)
        if b is None:
            return
        if key not in self.saved:
            self.saved[key] = _snap(m)
        nt = m.node_tree
        rgba = (col[0], col[1], col[2], 1.0)
        if emit:
            visual._inp(b, ["Base Color"], rgba)
            visual._inp(b, ["Emission Color", "Emission"], rgba)
        else:
            _unlink(nt, b.inputs["Base Color"])
            b.inputs["Base Color"].default_value = rgba
            b.inputs["Metallic"].default_value = metal
            _unlink(nt, b.inputs["Roughness"])
            b.inputs["Roughness"].default_value = rough
        m.diffuse_color = (col[0], col[1], col[2], m.diffuse_color[3])

    def restore(self):
        for key, snap in self.saved.items():
            m = self.MAT[key]
            b = visual._bsdf(m)
            vals, links, dc = snap
            for k, v in vals.items():
                b.inputs[k].default_value = v
            for k, srcs in links.items():
                _unlink(m.node_tree, b.inputs[k])
                for s in srcs:
                    m.node_tree.links.new(s, b.inputs[k])
            m.diffuse_color = dc
        self.saved.clear()


def _hero_cam(tmp):
    t = bpy.data.objects.get("torso")
    tp = t.matrix_world.translation + Vector((0, 0, -0.1)) if t else _target()
    return new_cam(tmp, "sc_hero", tp + Vector((2.2, -1.6, -0.55)), tp, 45, True, 4.0)


def _low_res():
    r = bpy.context.scene.render
    old = (r.resolution_x, r.resolution_y)
    r.resolution_x, r.resolution_y = 960, 720
    return lambda: (setattr(r, "resolution_x", old[0]), setattr(r, "resolution_y", old[1]))


def contact_sheet(paths, out, cols=3, bg=(0.06, 0.07, 0.08)):
    """把若干同尺寸 PNG 拼成一张（Blender 图像 API）。"""
    ims = []
    for p in paths:
        if p and os.path.exists(p):
            ims.append(bpy.data.images.load(p, check_existing=False))
    if not ims:
        return None
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    W, H = w * min(cols, len(ims)), h * rows
    canvas = np.empty((H, W, 4), dtype=np.float32)
    canvas[:] = (*bg, 1.0)
    for i, im in enumerate(ims):
        if tuple(im.size) != (w, h):
            im.scale(w, h)
        px = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
        r, c = divmod(i, cols)
        y0 = H - (r + 1) * h          # Blender 像素原点在左下
        canvas[y0:y0 + h, c * w:(c + 1) * w] = px.reshape(h, w, 4)
    img = bpy.data.images.new("sc_sheet", W, H, alpha=True)
    img.pixels.foreach_set(canvas.ravel())
    img.filepath_raw = out
    img.file_format = "PNG"
    img.save()
    for im in ims + [img]:
        bpy.data.images.remove(im)
    return out


def render_liveries(g, out_dir):
    B = SimpleNamespace(**g)
    tmp, lv = Temp(), Livery(B.MAT)
    cam = _hero_cam(tmp)
    rr = _low_res()
    out = []
    for name in LIVERIES:
        lv.apply(name)
        p = visual._render_still(cam, os.path.join(out_dir, f"WDH1_livery_{name}.png"))
        out += [p] if p else []
        lv.restore()
    rr()
    tmp.clear()
    sheet = contact_sheet(out, os.path.join(out_dir, "WDH1_liveries.png"), cols=3)
    return out + ([sheet] if sheet else [])


def apply_livery(g, name):
    """--livery NAME：主渲染使用该涂装（不恢复）。"""
    if name not in LIVERIES:
        print(f"[WDH-1] 未知涂装 {name}，可选 {list(LIVERIES)}")
        return
    Livery(SimpleNamespace(**g).MAT).apply(name)
    print(f"[WDH-1] 涂装: {name}")


# ===========================================================================
# R19 任务故事板
# ===========================================================================
def _set_steer(deg):
    for nm in ("FL", "FR", "RL", "RR"):
        s = bpy.data.objects.get(f"swerve_{nm}_steer")
        if s:
            s.rotation_euler = (0, 0, math.radians(deg))


def _set_fingers(curl):
    for side, s in (("L", 1), ("R", -1)):
        for fn in [f"finger{i}" for i in range(4)] + ["thumb"]:
            k = 1.2 if fn == "thumb" else 1.0
            for j in range(3):
                o = bpy.data.objects.get(f"arm_{side}_hand_{fn}_j{j}")
                if o:
                    o.rotation_euler = (math.radians(-s * curl * k * (1 + 0.3 * j)), 0, 0)


STORY = (  # 标题(英, 中), 姿态覆盖, 底盘 x 偏移, 舵轮角, 手指, 持箱, 机位(相对目标, 目标物体, 镜头)
    (("Approach", "接近货架"), {}, -0.4, 0, 18, False, ((-2.4, -1.8, 0.4), "torso", 40)),
    (("Align", "横移对位"), {"neck_pitch": 20}, 0.0, 90, 18, False,
     ((-0.9, -0.5, 0.35), "head", 32)),
    (("Lift & reach", "升降 + 前伸"),
     {"lift": 0.16, "neck_pitch": 25, "arm_L": [-80, 10, 0, -30, 0, -40, 0],
      "arm_R": [-80, -10, 0, -30, 0, -40, 0]}, 0.0, 0, 18, False,
     ((2.3, -2.0, 0.2), "torso", 40)),
    (("Grasp", "抓取"),
     {"lift": 0.16, "neck_pitch": 25, "arm_L": [-80, 10, 0, -30, 0, -40, 0],
      "arm_R": [-80, -10, 0, -30, 0, -40, 0]}, 0.0, 0, 50, True,
     ((0.35, -0.75, 0.15), "arm_R_hand", 60)),
    (("Retrieve", "取出"),
     {"lift": 0.1, "neck_pitch": 15, "arm_L": [-45, 10, 0, -90, 0, -20, 0],
      "arm_R": [-45, -10, 0, -90, 0, -20, 0]}, -0.15, 0, 50, True,
     ((2.3, -2.0, 0.2), "torso", 40)),
    (("Transfer", "转身转运"),
     {"waist_yaw": 90, "arm_L": [-45, 10, 0, -90, 0, -20, 0],
      "arm_R": [-45, -10, 0, -90, 0, -20, 0]}, -0.15, 0, 50, True,
     ((2.6, -2.6, 2.4), "torso", 32)),
)


def _tote(tmp, B):
    """周转箱：挂在右手（两手之间居中，左右手 y 对称）。"""
    h = bpy.data.objects.get("arm_R_hand")
    if h is None:
        return
    mk = "env_tote"
    if mk not in B.MAT:
        B.MAT[mk] = B.make_mat(mk, (0.1, 0.3, 0.7), 0.0, 0.45)
    hl = bpy.data.objects.get("arm_L_hand")
    bpy.context.view_layer.update()
    mid = (h.matrix_world.translation + hl.matrix_world.translation) / 2 if hl else \
        h.matrix_world.translation
    ob = B.Part("sc_story_tote", B.MAT[mk], None, coll=TMP_COLL) \
        .rtube((0.36, 0.26, 0.18), 0.02, 0.004, loc=(0, 0, 0)) \
        .rbox((0.36, 0.26, 0.004), 0.02, loc=(0, 0, -0.088)).done()
    ob.location = mid + Vector((0.06, 0, -0.12))
    tmp.add(ob)


def render_storyboard(g, out_dir):
    B = SimpleNamespace(**g)
    root = bpy.data.objects["WDH1_root"]
    loc0 = root.location.copy()
    names = [o.name for o in bpy.data.objects if o.users_collection
             and o.users_collection[0].name == "Joints"]
    saver = PoseSaver(names)
    built_env = False
    if not bpy.data.objects.get("env_shelf_front_uprights"):
        visual.warehouse(B)
        built_env = True
    hs = HideSet()
    for nm in ("env_studio_backdrop", "floor"):
        o = bpy.data.objects.get(nm)
        if o:
            hs.hide(o)
    rr = _low_res()
    wk = emat(B, "sc_legend_txt", (0.95, 0.95, 0.95), 3.0)
    out = []
    # 根物体没有限位；横移用 root.location，舵轮转向在限位（±180°）内
    for i, ((en, zh), over, dx, steer, curl, tote, (off, tgt, lens)) in enumerate(STORY):
        tmp = Temp()
        B.set_pose(over)
        root.location = loc0 + Vector((dx, 0, 0))
        _set_steer(steer)
        _set_fingers(curl)
        bpy.context.view_layer.update()
        if tote:
            _tote(tmp, B)
        t = bpy.data.objects[tgt].matrix_world.translation.copy()
        cam = new_cam(tmp, f"sc_story_cam{i}", t + Vector(off), t, lens, True, 4.0)
        hw, hh = cam_half(cam, 1.0)
        text(tmp, B, f"sc_story_t{i}", f"{i + 1}  {tr(en, zh)}", hh * 0.075, wk, cam,
             (-hw * 0.92, -hh * 0.85, -1.0), "LEFT")
        p = visual._render_still(cam, os.path.join(out_dir, f"WDH1_story_{i + 1}.png"))
        out += [p] if p else []
        tmp.clear()
    root.location = loc0
    saver.restore()
    rr()
    hs.restore()
    if built_env:
        for o in [o for o in bpy.data.objects if o.name.startswith("env_")
                  and o.name != "env_studio_backdrop"]:
            bpy.data.objects.remove(o, do_unlink=True)
    sheet = contact_sheet(out, os.path.join(out_dir, "WDH1_storyboard.png"), cols=3)
    return out + ([sheet] if sheet else [])


# ===========================================================================
# R20 X 光透视图
# ===========================================================================
def _fresnel_mat(B):
    key = "sc_xray_edge"
    if key in B.MAT:
        return B.MAT[key]
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.25
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.35, 0.65, 1.0, 1)
    tp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    ma = nt.nodes.new("ShaderNodeMath")
    ma.operation = "MULTIPLY"
    ma.inputs[1].default_value = 2.5
    nt.links.new(lw.outputs["Facing"], ma.inputs[0])
    nt.links.new(ma.outputs[0], em.inputs["Strength"])
    nt.links.new(lw.outputs["Facing"], mx.inputs["Fac"])
    nt.links.new(tp.outputs[0], mx.inputs[1])
    nt.links.new(em.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "BLENDED"
    if hasattr(m, "blend_method"):
        try:
            m.blend_method = "BLEND"
        except TypeError:
            pass
    B.MAT[key] = m
    return m


XRAY_CLASSES = (  # (判定, 颜色, 强度)
    (lambda o, mk, cn: mk in ("copper", "magnet"), (1.0, 0.45, 0.08), 6.0),
    (lambda o, mk, cn: mk == "cell", (0.1, 0.9, 1.0), 4.0),
    (lambda o, mk, cn: mk in ("pcb", "chip") or cn == "Electronics", (0.2, 1.0, 0.35), 4.0),
    (lambda o, mk, cn: cn == "Sensors", (0.75, 0.35, 1.0), 5.0),
    (lambda o, mk, cn: cn == "Cables", (1.0, 0.85, 0.1), 3.0),
)


class WorldSwap:
    def __init__(self, col):
        w = bpy.context.scene.world
        self.bg = w.node_tree.nodes.get("Background") if w and w.node_tree else None
        if self.bg:
            self.old = (tuple(self.bg.inputs[0].default_value),
                        self.bg.inputs[1].default_value)
            self.bg.inputs[0].default_value = (*col, 1.0)
            self.bg.inputs[1].default_value = 1.0

    def restore(self):
        if self.bg:
            self.bg.inputs[0].default_value, self.bg.inputs[1].default_value = self.old


def render_xray(g, out_dir):
    B = SimpleNamespace(**g)
    tmp, sw, hs = Temp(), MatSwap(), HideSet()
    edge = _fresnel_mat(B)
    cls_m = [B.MAT[emat(B, f"sc_xr_{i}", c, s)] for i, (_, c, s) in enumerate(XRAY_CLASSES)]
    for ob in robot_objects():
        mk, cn = eng._mat_key(ob), ob.users_collection[0].name
        for (fn, _, _), m in zip(XRAY_CLASSES, cls_m):
            if fn(ob, mk, cn):
                sw.set(ob, m)
                break
        else:
            if cn == "Labels":
                hs.hide(ob)
            else:
                sw.set(ob, edge)
    for ob in bpy.data.objects:
        if ob.type == "LIGHT" or (ob.users_collection and
                                  ob.users_collection[0].name == visual.ENV):
            hs.hide(ob)
    ws = WorldSwap((0.004, 0.008, 0.02))
    t = _target()
    cam = new_cam(tmp, "sc_xray_cam", t + Vector((3.3, -2.9, 0.7)), t, 35)
    legend(tmp, B, cam, [(tr("Motors (copper / magnets)", "电机（绕组 / 磁钢）"),
                          XRAY_CLASSES[0][1]),
                         (tr("Battery cells", "电芯"), XRAY_CLASSES[1][1]),
                         (tr("Electronics / PCBA", "电子 / PCBA"), XRAY_CLASSES[2][1]),
                         (tr("Sensors", "传感器"), XRAY_CLASSES[3][1]),
                         (tr("Harness", "线束"), XRAY_CLASSES[4][1])],
           tr("X-ray view", "X 光透视"))
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_xray.png"))
    ws.restore()
    sw.restore()
    hs.restore()
    tmp.clear()
    return p


# ===========================================================================
# R21 整机分系统爆炸图
# ===========================================================================
def _modules(B):
    L, W = B.BASE_L, B.BASE_W
    mods = [("battery_pack", (0, 0, -0.45), ("Battery pack", "电池包")),
            ("lift", (0, 0, 0.35), ("Lift + upper body", "升降 + 上身")),
            ("neck_base", (0, 0, 0.30), ("Head", "头颈")),
            ("arm_L_shoulder", (0, 0.35, 0), ("Left arm", "左臂")),
            ("arm_R_shoulder", (0, -0.35, 0), ("Right arm", "右臂"))]
    for nm, sx, sy in (("FL", 1, 1), ("FR", 1, -1), ("RL", -1, 1), ("RR", -1, -1)):
        d = Vector((sx * L, sy * W, 0)).normalized() * 0.35
        mods.append((f"swerve_{nm}", (d.x, d.y, -0.1),
                     ((f"Swerve {nm}", f"舵轮 {nm}") if nm == "FR" else None)))
    return mods


SHELL_LIFT = ("base_shell_top", "base_shell_skirt", "base_parting_line", "base_side_vents",
              "base_top_seal", "base_shell_top_ribs", "base_shell_top_bosses",
              "base_skirt_snaps", "base_top_screws", "base_top_screws_washers",
              "base_top_screws_socket", "front_logo", "base_light_strip",
              "base_rear_exhaust_grille")


def render_explode_all(g, out_dir):
    B = SimpleNamespace(**g)
    tmp = Temp()
    saved = {}
    guide = emat(B, "sc_guide", (0.4, 0.8, 1.0), 3.0)
    wk = emat(B, "sc_legend_txt", (0.95, 0.95, 0.95), 3.0)
    t = _target()
    cam = new_cam(tmp, "sc_exa_cam", t + Vector((3.6, -3.4, 1.9)), t + Vector((0, 0, -0.1)),
                  30)

    def move(ob, off):
        a = ob.matrix_world.translation.copy()
        ob.matrix_world = Matrix.Translation(Vector(off)) @ ob.matrix_world
        return a

    # 先统一保存原始矩阵（模块有嵌套：neck_base 在 lift 之下），并临时关闭关节限位
    bpy.context.view_layer.update()
    for nm in [m[0] for m in _modules(B)] + list(SHELL_LIFT):
        ob = bpy.data.objects.get(nm)
        if ob:
            saved[nm] = ob.matrix_world.copy()
    muted = []
    for nm in saved:
        con = bpy.data.objects[nm].constraints.get("JointLimit")
        if con and not con.mute:
            con.mute = True
            muted.append(con)

    labels = []
    for nm, off, lab in _modules(B):
        ob = bpy.data.objects.get(nm)
        if ob is None:
            continue
        bpy.context.view_layer.update()
        a = move(ob, off)
        bpy.context.view_layer.update()
        b = ob.matrix_world.translation.copy()
        n = max(2, int((b - a).length / 0.03))
        for k in range(n + 1):
            p = a.lerp(b, k / n)
            tmp.add(B.Part(f"sc_exa_g_{nm}_{k}", B.MAT[guide], None, coll=TMP_COLL)
                    .sph(0.004, loc=tuple(p), seg=8).done())
        if lab:
            labels.append((b, lab))
    for nm in SHELL_LIFT:
        ob = bpy.data.objects.get(nm)
        if ob:
            move(ob, (0, 0, 0.15))
    bpy.context.view_layer.update()
    for i, (p, (en, zh)) in enumerate(labels):
        ob = text(tmp, B, f"sc_exa_l{i}", tr(en, zh), 0.045, wk, None,
                  tuple(p + Vector((0, 0, 0.12))))
        c = ob.constraints.new("TRACK_TO")
        c.target, c.track_axis, c.up_axis = cam, "TRACK_Z", "UP_Y"
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_explode_all.png"))
    # 先恢复父物体再恢复子物体：按层级深度排序
    def depth(o):
        d = 0
        while o.parent:
            o, d = o.parent, d + 1
        return d
    for nm in sorted(saved, key=lambda n: depth(bpy.data.objects[n])):
        bpy.data.objects[nm].matrix_world = saved[nm]
        bpy.context.view_layer.update()
    for con in muted:
        con.mute = False
    bpy.context.view_layer.update()
    tmp.clear()
    return p


# ===========================================================================
# R22 夜间 / 灯效模式
# ===========================================================================
EMIT_KEYS = ("led_blue", "led_white", "led_green", "oled", "screen")


def _glare_on(sc):
    """合成器 Glare（Blender 4.x / 5.x API 差异较大，全部 try 保护）。返回恢复函数。"""
    try:
        if hasattr(sc, "compositing_node_group"):          # 5.x
            ng = bpy.data.node_groups.new("sc_night_comp", "CompositorNodeTree")
            old = sc.compositing_node_group
            n, L = ng.nodes, ng.links
            if hasattr(ng, "interface"):
                ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            rl = n.new("CompositorNodeRLayers")
            gl = n.new("CompositorNodeGlare")
            go = n.new("NodeGroupOutput")
            for k, v in (("glare_type", "BLOOM"), ("quality", "HIGH")):
                visual._set(gl, k, v)
            for k, v in (("Threshold", 1.0), ("Size", 0.6), ("Strength", 1.0)):
                if k in gl.inputs:
                    gl.inputs[k].default_value = v
            L.new(rl.outputs["Image"], gl.inputs["Image"])
            L.new(gl.outputs["Image"], go.inputs[0])
            sc.compositing_node_group = ng
            return lambda: (setattr(sc, "compositing_node_group", old),
                            bpy.data.node_groups.remove(ng))
        old_use = sc.use_nodes
        sc.use_nodes = True
        nt = sc.node_tree
        rl = next((x for x in nt.nodes if x.type == "R_LAYERS"), None) or \
            nt.nodes.new("CompositorNodeRLayers")
        co = next((x for x in nt.nodes if x.type == "COMPOSITE"), None) or \
            nt.nodes.new("CompositorNodeComposite")
        gl = nt.nodes.new("CompositorNodeGlare")
        visual._set(gl, "glare_type", "FOG_GLOW" if not hasattr(gl, "glare_type") or
                    "BLOOM" not in {i.identifier for i in
                                    gl.bl_rna.properties["glare_type"].enum_items}
                    else "BLOOM")
        visual._set(gl, "threshold", 1.0)
        visual._set(gl, "size", 8)
        old_links = [(l_.from_socket, l_.to_socket) for l_ in co.inputs["Image"].links]
        nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
        nt.links.new(gl.outputs["Image"], co.inputs["Image"])

        def undo():
            nt.nodes.remove(gl)
            for a, b in old_links:
                nt.links.new(a, b)
            sc.use_nodes = old_use
        return undo
    except Exception as e:     # noqa: BLE001
        print(f"[WDH-1] 合成器辉光不可用: {e}")
        return lambda: None


def render_night(g, out_dir):
    B = SimpleNamespace(**g)
    sc = bpy.context.scene
    tmp, hs = Temp(), HideSet()
    lights = {o.name: o.data.energy for o in bpy.data.objects if o.type == "LIGHT"}
    for n in lights:
        bpy.data.objects[n].data.energy *= 0.06
    emits = {}
    for k in EMIT_KEYS:
        b = visual._bsdf(B.MAT.get(k))
        if b and "Emission Strength" in b.inputs:
            emits[k] = b.inputs["Emission Strength"].default_value
            b.inputs["Emission Strength"].default_value *= 3.0
    ws = WorldSwap((0.002, 0.003, 0.006))
    bloom_old = getattr(sc.eevee, "use_bloom", None)
    visual._set(sc.eevee, "use_bloom", True)
    undo_glare = _glare_on(sc) if bloom_old is None else (lambda: None)
    for o in bpy.data.objects:
        if o.users_collection and o.users_collection[0].name == visual.ENV:
            hs.hide(o)
    fl = bpy.data.objects.get("floor")
    if fl:
        hs.hide(fl)
    mirror = cmat(B, "sc_night_floor", (0.01, 0.01, 0.012))
    b = visual._bsdf(mirror)
    visual._inp(b, ["Roughness"], 0.08)
    visual._inp(b, ["Metallic"], 0.6)
    tmp.add(B.Part("sc_night_floor", mirror, None, coll=TMP_COLL)
            .cyl(4.0, 0.01, loc=(0, 0, -0.005), seg=64).done())
    ld = bpy.data.lights.new("sc_night_rim", "AREA")
    ld.energy, ld.size, ld.color = 700, 1.2, (0.55, 0.75, 1.0)
    rim = tmp.add(bpy.data.objects.new("sc_night_rim", ld))
    bpy.data.collections[TMP_COLL].objects.link(rim)
    rim.location = (-2.2, 1.8, 2.6)
    c = rim.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = bpy.data.objects["CameraTarget"], "TRACK_NEGATIVE_Z", "UP_Y"
    cam = _hero_cam(tmp)
    cam.data.dof.aperture_fstop = 2.8
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_night.png"))
    undo_glare()
    if bloom_old is not None:
        visual._set(sc.eevee, "use_bloom", bloom_old)
    for n, e in lights.items():
        if n in bpy.data.objects:
            bpy.data.objects[n].data.energy = e
    for k, v in emits.items():
        visual._bsdf(B.MAT[k]).inputs["Emission Strength"].default_value = v
    ws.restore()
    hs.restore()
    tmp.clear()
    return p


# ===========================================================================
# R23 产品规格海报
# ===========================================================================
def _specs(out_dir):
    import csv as _csv
    import json
    s = {}
    try:
        with open(os.path.join(out_dir, "WDH1_summary.json"), encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError):
        pass
    dof = 0
    try:
        with open(os.path.join(out_dir, "WDH1_joints.csv"), encoding="utf-8-sig") as f:
            for r in _csv.DictReader(f):
                if "wheel" in r["关节"] or "steer" in r["关节"]:
                    continue
                if re.search(r"_j[12]$", r["关节"]):   # 手指耦合节，不计主动自由度
                    continue
                dof += 1
    except (OSError, KeyError):
        pass
    h = s.get("bbox_m", {}).get("size", [0, 0, 0])[2]
    return [
        (tr("Height", "整机高度"), f"{h:.2f} m"),
        (tr("Weight", "整机质量"), f"{s.get('total_mass_kg', 0):.0f} kg"),
        (tr("Active DoF", "主动自由度"), f"{dof}"),
        (tr("Payload / arm", "单臂负载"), "3 kg"),
        (tr("Runtime", "续航"), f"{2300 / 350:.1f} h"),
        (tr("Top speed", "最高速度"), "1.5 m/s"),
    ]


def render_poster(g, out_dir):
    B = SimpleNamespace(**g)
    sc = bpy.context.scene
    tmp, hs = Temp(), HideSet()
    r = sc.render
    old = (r.resolution_x, r.resolution_y)
    r.resolution_x, r.resolution_y = 1600, 2400
    for o in bpy.data.objects:
        if o.users_collection and o.users_collection[0].name == visual.ENV:
            hs.hide(o)
    ws = WorldSwap((0.008, 0.01, 0.016))
    t = _target()
    cam = new_cam(tmp, "sc_poster_cam", t + Vector((3.9, -1.4, -0.35)), t + Vector((0, 0, 0.18)),
                  50, True, 5.6)
    cam.data.sensor_fit = "VERTICAL"
    glow = emat(B, "sc_poster_glow", (0.15, 0.35, 0.9), 0.8)
    d = (cam.location - t).normalized()
    disc = tmp.add(B.Part("sc_poster_glow", B.MAT[glow], None, coll=TMP_COLL)
                   .cyl(1.3, 0.01, seg=96).done())
    disc.location = t - d * 1.4 + Vector((0, 0, 0.2))
    disc.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    bpy.context.view_layer.update()
    hh = cam.data.sensor_height / 2 / cam.data.lens     # VERTICAL 适配：sensor_height 对应画面高
    cam.data.sensor_height = cam.data.sensor_width        # 36 mm 竖向，与横幅主图视野一致
    hh = cam.data.sensor_height / 2 / cam.data.lens
    hw = hh * 1600 / 2400
    wk = emat(B, "sc_legend_txt", (0.95, 0.95, 0.95), 3.0)
    ak = emat(B, "sc_poster_accent", (0.35, 0.7, 1.0), 4.0)
    text(tmp, B, "sc_poster_title", "WDH-1", hh * 0.16, wk, cam, (0, hh * 0.80, -1.0))
    text(tmp, B, "sc_poster_sub", tr("Wheeled Dual-Arm Humanoid", "轮式双臂人形机器人"),
         hh * 0.05, ak, cam, (0, hh * 0.66, -1.0))
    specs = _specs(out_dir)
    for i, (k, v) in enumerate(specs):
        c, rr_ = i % 3, i // 3
        x = (c - 1) * hw * 0.62
        y = -hh * 0.70 - rr_ * hh * 0.17
        text(tmp, B, f"sc_poster_v{i}", v, hh * 0.065, wk, cam, (x, y, -1.0))
        text(tmp, B, f"sc_poster_k{i}", k, hh * 0.03, ak, cam, (x, y - hh * 0.062, -1.0))
    tmp.add(B.Part("sc_poster_rule", B.MAT[ak], cam, coll=TMP_COLL)
            .box((hw * 1.7, hh * 0.003, 0.0005), loc=(0, -hh * 0.58, -1.0)).done())
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_poster.png"))
    r.resolution_x, r.resolution_y = old
    ws.restore()
    hs.restore()
    tmp.clear()
    return p


# ===========================================================================
# R26 开机短片
# ===========================================================================
SLEEP_POSE = {"lift": -0.09, "neck_pitch": 40, "waist_pitch": 10,
              "arm_L": [-10, 5, 0, -120, 0, -60, 0], "arm_R": [-10, -5, 0, -120, 0, -60, 0]}
DEFAULT_POSE = {}   # set_pose({}) = POSE


def _key_joints(frame):
    for o in bpy.data.objects:
        if o.users_collection and o.users_collection[0].name == "Joints" and \
                eng.joint_rule(o.name):
            o.keyframe_insert("rotation_euler", frame=frame)
            o.keyframe_insert("location", frame=frame)


def _key_pose(B, frame, over, curl=None):
    B.set_pose(over)
    if curl is not None:
        _set_fingers(curl)
    _key_joints(frame)


def render_film(g, out_dir):
    B = SimpleNamespace(**g)
    sc = bpy.context.scene
    tmp = Temp()
    draft = sc.render.resolution_x < 1500
    N = 120 if draft else 240
    if getattr(B, "SMOKE", False):
        N = 12
    f = lambda t: max(1, int(round(1 + t * (N - 1))))    # noqa: E731
    names = [o.name for o in bpy.data.objects if o.users_collection
             and o.users_collection[0].name == "Joints"]
    saver = PoseSaver(names)
    # R37 表情屏：醒来眨眼 → 惊讶 → 挥手时笑 → 专注收尾
    faces = {}
    try:
        import wdh1_showcase2 as s2
        faces = s2.build_faces(g)
        for t, fc in ((0.0, "blink"), (0.38, "blink"), (0.42, "wow"), (0.5, "smile"),
                      (0.86, "focus"), (0.95, "smile")):
            s2.key_face(faces, f(t), fc)
    except Exception as e:     # noqa: BLE001
        print(f"[WDH-1] 表情动画跳过: {e}")
    # 关节动画
    _key_pose(B, f(0.0), SLEEP_POSE, 80)
    _key_pose(B, f(0.25), SLEEP_POSE, 80)
    _key_pose(B, f(0.45), DEFAULT_POSE, 18)
    wave = {"neck_yaw": -25, "neck_pitch": 5,
            "arm_R": [-150, -20, 0, -60, 0, 0, 0]}
    _key_pose(B, f(0.55), wave, 10)
    for k, t in enumerate((0.62, 0.69, 0.76, 0.83)):
        w = dict(wave)
        w["arm_R"] = [-150, -20, 0, -60, 0, 30 if k % 2 == 0 else -30, 0]
        _key_pose(B, f(t), w, 10)
    _key_pose(B, f(1.0), DEFAULT_POSE, 18)
    # 灯光：场景灯 25%→40% 逐盏亮起
    lights = [o for o in bpy.data.objects if o.type == "LIGHT"]
    e0 = {o.name: o.data.energy for o in lights}
    for i, o in enumerate(lights):
        o.data.energy = 0.0
        o.data.keyframe_insert("energy", frame=1)
        o.data.keyframe_insert("energy", frame=f(0.25 + 0.02 * i))
        o.data.energy = e0[o.name]
        o.data.keyframe_insert("energy", frame=f(0.32 + 0.02 * i))
    # 眼灯 / 表情屏 / 胸前屏：闪两下后点亮
    emit0 = {}
    for k in ("led_white", "oled", "screen"):
        b = visual._bsdf(B.MAT.get(k))
        if not (b and "Emission Strength" in b.inputs):
            continue
        s = b.inputs["Emission Strength"]
        emit0[k] = s.default_value
        for t, v in ((0.0, 0), (0.26, 0), (0.28, 1), (0.30, 0), (0.33, 1), (0.35, 0),
                     (0.38, 1)):
            s.default_value = emit0[k] * v
            s.keyframe_insert("default_value", frame=f(t))
    # 镜头：头部近景 → 3/4 全景
    hd = bpy.data.objects["head"]
    bpy.context.view_layer.update()
    tgt_ob = tmp.add(bpy.data.objects.new("sc_film_target", None))
    bpy.data.collections[TMP_COLL].objects.link(tgt_ob)
    cd = bpy.data.cameras.new("sc_film_cam")
    cam = tmp.add(bpy.data.objects.new("sc_film_cam", cd))
    bpy.data.collections[TMP_COLL].objects.link(cam)
    c = cam.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = tgt_ob, "TRACK_NEGATIVE_Z", "UP_Y"
    cd.dof.use_dof, cd.dof.focus_object, cd.dof.aperture_fstop = True, tgt_ob, 2.8
    t_full = _target()
    for t, cl, tl, lens in ((0.0, (0.9, -0.5, 1.45), (0.03, 0, 1.35), 85),
                            (0.3, (0.8, -0.45, 1.5), (0.03, 0, 1.4), 85),
                            (0.6, (2.4, -1.9, 1.2), tuple(t_full + Vector((0, 0, 0.2))), 50),
                            (1.0, (3.2, -2.5, 1.4), tuple(t_full), 40)):
        cam.location, tgt_ob.location, cd.lens = cl, tl, lens
        cam.keyframe_insert("location", frame=f(t))
        tgt_ob.keyframe_insert("location", frame=f(t))
        cd.keyframe_insert("lens", frame=f(t))
    _ = hd
    # 渲染
    ims = sc.render.image_settings
    old = (ims.file_format, getattr(ims, "media_type", None), sc.render.filepath,
           sc.frame_start, sc.frame_end, sc.camera)
    sc.frame_start, sc.frame_end, sc.camera = 1, N, cam
    sc.render.filepath = visual._video_output(sc, os.path.join(out_dir, "WDH1_film.mp4"),
                                              os.path.join(out_dir, "film"))
    path = sc.render.filepath
    try:
        bpy.ops.render.render(animation=True)
    finally:
        if old[1] is not None:
            visual._set(ims, "media_type", old[1])
        ims.file_format = old[0]
        sc.render.filepath, sc.frame_start, sc.frame_end, sc.camera = old[2:]
        # 清除动画并恢复
        for o in bpy.data.objects:
            if o.name in names:
                o.animation_data_clear()
        for o in lights:
            if o.name in bpy.data.objects:
                o.data.animation_data_clear()
                o.data.energy = e0[o.name]
        for k, v in emit0.items():
            m = B.MAT[k]
            ad = m.node_tree.animation_data
            if ad is not None:
                ad.action = None      # 只卸载关键帧动作（5.0 分层动作兼容），保留驱动
            visual._bsdf(m).inputs["Emission Strength"].default_value = v
        if faces:
            s2.clear_face_anim(faces)
        saver.restore()
        sc.frame_set(1)
        tmp.clear()
    return path


# ===========================================================================
# R27 人体比例
# ===========================================================================
def _human(tmp, B, x, y, h=1.75):
    m = cmat(B, "sc_human", (0.55, 0.57, 0.6))
    k = h / 1.75
    p = B.Part("sc_human", m, None, coll=TMP_COLL)
    for sy in (-1, 1):
        p.cone(0.055 * k, 0.07 * k, 0.82 * k, loc=(x, y + sy * 0.09 * k, 0.41 * k), seg=20)
        p.cone(0.04 * k, 0.05 * k, 0.62 * k, loc=(x, y + sy * 0.23 * k, 1.12 * k), seg=16)
    p.cone(0.15 * k, 0.2 * k, 0.62 * k, loc=(x, y, 1.13 * k), seg=24, scale=(0.65, 1, 1))
    p.cyl(0.045 * k, 0.08 * k, loc=(x, y, 1.48 * k), seg=16)
    p.sph(0.11 * k, loc=(x, y, 1.62 * k), scale=(0.9, 0.8, 1.15), seg=24)
    return tmp.add(p.done(smooth=True))


def render_scale(g, out_dir):
    B = SimpleNamespace(**g)
    tmp = Temp()
    mn, mx = robot_bbox()
    hy = mn.y - 0.45
    _human(tmp, B, 0.0, hy)
    c = Vector(((mn.x + mx.x) / 2, (mn.y + hy - 0.25 + mx.y) / 2, 1.0))
    S = 3.0
    cam = _ortho_cam(tmp, "sc_scale_cam", (c.x + 6, c.y, c.z), c, S)
    ov = Overlay(tmp, B, cam, S)
    _, fy = ov.uv((0, 0, 0))
    ux0, _ = ov.uv((0, mx.y, 0))
    ux1, ry = ov.uv((0, mn.y, mx.z))
    hx, hyy = ov.uv((0, hy, 1.75))
    ov.line([(-S / 2 * 0.95, fy), (S / 2 * 0.95, fy)], S * 0.0006)
    # 人在哪一侧，机器人高度就标在另一侧，两条尺寸线不交叉
    rmid = (ux0 + ux1) / 2
    away = -1 if hx > rmid else 1
    redge = max(ux0, ux1) if away > 0 else min(ux0, ux1)
    ov.vdim(fy, ry, redge, redge + away * S * 0.06, f"WDH-1  {mx.z * 1000:.0f}")
    ov.vdim(fy, hyy, hx, hx - away * S * 0.08, f"{tr('Human', '人')}  1750")
    ov.label(0, S / 2 * 0.62, tr("Scale reference", "尺度对比"), S * 0.028)
    restore = _plain_world()
    with visual.env_hidden():
        p = visual._render_still(cam, os.path.join(out_dir, "WDH1_scale.png"))
    restore()
    tmp.clear()
    return p


# ===========================================================================
# R28 机队
# ===========================================================================
def render_fleet(g, out_dir):
    B = SimpleNamespace(**g)
    tmp, hs = Temp(), HideSet()
    # 源集合不挂到场景下，只作实例源：主机器人仍按原集合渲染，不会被连带隐藏
    src = bpy.data.collections.new("sc_fleet_src")
    obs = robot_objects()
    for o in obs:
        src.objects.link(o)
    # 远处实例会穿过影棚背景墙：临时隐藏环境，改用一块大地面
    for o in bpy.data.objects:
        if o.users_collection and o.users_collection[0].name == visual.ENV:
            hs.hide(o)
    fm = B.MAT.get("env_backdrop") or cmat(B, "sc_fleet_floor", (0.16, 0.165, 0.175))
    tmp.add(B.Part("sc_fleet_floor", fm, None, coll=TMP_COLL)
            .box((30, 30, 0.02), loc=(0, 0, -0.01)).done())
    inst = []
    for i, (x, y) in enumerate(((-1.6, 1.3), (-1.6, -1.3), (-3.2, 2.2), (-3.2, -0.4))):
        e = bpy.data.objects.new(f"sc_fleet_{i}", None)
        e.instance_type, e.instance_collection = "COLLECTION", src
        e.location = (x, y, 0)
        e.rotation_euler = (0, 0, math.radians(8 * (i - 1.5)))
        bpy.data.collections[TMP_COLL].objects.link(e)
        inst.append(tmp.add(e))
    t = _target()
    cam = new_cam(tmp, "sc_fleet_cam", t + Vector((3.0, -2.6, -0.45)), t + Vector((-1.4, 0.3, 0)),
                  28, True, 4.0)
    cam.data.dof.focus_distance = (cam.location - t).length
    p = visual._render_still(cam, os.path.join(out_dir, "WDH1_fleet.png"))
    tmp.clear()
    hs.restore()
    for o in obs:
        if o.name in bpy.data.objects:
            src.objects.unlink(o)
    bpy.data.collections.remove(src)
    return p


# ===========================================================================
# R29 网页 3D 查看器（热点坐标）
# ===========================================================================
def write_hotspots(out_dir):
    import json
    hs = []
    for name, en, zh in CALLOUTS:
        ob = bpy.data.objects.get(name)
        if ob is None:
            continue
        a, b = wbox(ob)
        p = (a + b) / 2
        hs.append({"id": name, "en": en, "zh": zh,
                   "pos": [round(p.x, 4), round(p.z, 4), round(-p.y, 4)]})
    path = os.path.join(out_dir, "WDH1_hotspots.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(hs, f, ensure_ascii=False, indent=1)
    return path


# ===========================================================================
# 调度
# ===========================================================================
TASKS = (  # 参数, 函数, 说明（--showcase 执行全部）
    ("--callouts", render_callouts, "R13 标注图"),
    ("--dims", render_dims, "R14 尺寸标注图"),
    ("--workspace", render_workspace, "R15 工作空间"),
    ("--systems", render_systems, "R16 系统着色 / 线束"),
    ("--stability", render_stability, "R17 重心稳定性"),
    ("--liveries", render_liveries, "R18 涂装对比"),
    ("--storyboard", render_storyboard, "R19 任务故事板"),
    ("--xray", render_xray, "R20 X 光透视"),
    ("--explode-all", render_explode_all, "R21 整机爆炸图"),
    ("--night", render_night, "R22 夜间灯效"),
    ("--poster", render_poster, "R23 规格海报"),
    ("--scale", render_scale, "R27 人体比例"),
    ("--fleet", render_fleet, "R28 机队"),
    ("--film", render_film, "R26 开机短片"),     # 最慢，放最后
)
NOT_IN_SHOWCASE = {"--film"}      # --showcase 不含短片（需显式 --film 或 --smoke）


def _extend_tasks():
    """R31–R37：wdh1_showcase2 的展示项插到短片之前。"""
    global TASKS
    try:
        import importlib
        import wdh1_showcase2 as s2
        importlib.reload(s2)
    except ImportError as e:
        print(f"[WDH-1] wdh1_showcase2 不可用: {e}")
        return
    have = {f for f, _, _ in TASKS}
    new = tuple(t for t in s2.EXTRA_TASKS if t[0] not in have)
    if new:
        TASKS = TASKS[:-1] + new + TASKS[-1:]


def run(g, args, out_dir):
    import json
    import time
    _extend_tasks()
    every = "--showcase" in args
    smoke = "--smoke" in args
    status, out = {}, []
    for flag, fn, desc in TASKS:
        if not (flag in args or smoke or (every and flag not in NOT_IN_SHOWCASE)):
            continue
        t0 = time.time()
        try:
            res = _as_list(fn(g, out_dir))
            status[flag] = {"ok": True, "desc": desc, "files": res,
                            "sec": round(time.time() - t0, 1)}
        except Exception as e:     # noqa: BLE001  单项失败不影响其它展示图
            import traceback
            tb = traceback.format_exc()
            print(tb)
            print(f"[WDH-1] {desc} 失败: {e}")
            status[flag] = {"ok": False, "desc": desc, "error": str(e),
                            "trace": tb.splitlines()[-6:], "sec": round(time.time() - t0, 1)}
            continue
        for p in res:
            print(f"[WDH-1] {desc} → {p}")
        out += res
    if status:
        p = os.path.join(out_dir, "WDH1_showcase_status.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(status, f, ensure_ascii=False, indent=1)
        bad = [k for k, v in status.items() if not v["ok"]]
        print(f"[WDH-1] 展示图 {len(status) - len(bad)}/{len(status)} 成功"
              + (f"，失败: {bad}" if bad else "") + f" → {p}")
    return out
