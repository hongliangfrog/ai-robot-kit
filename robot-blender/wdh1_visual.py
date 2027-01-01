"""
WDH-1 画面模块（R6–R9、R11，方案见 iterations/）。

在工程产物（BOM / 干涉 / URDF / GLB）全部输出之后才调用，不影响工程数据：
    visual.apply(globals(), cfg)          # R6 渲染参数 + 布光，R7 材质，R8 场景
    visual.render_shots(out_dir, cfg)     # R9 多机位
    visual.render_turntable(out_dir, cfg) # R9 转台
    visual.render_cutaway(globals(), out_dir, cfg)   # R11 关节模组剖切 / 爆炸
环境物体放在 Environment 集合（wdh1_eng 已排除）。
"""
import math
import os
import random
from contextlib import contextmanager
from types import SimpleNamespace

import bpy
from mathutils import Vector

ENV = "Environment"


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
def parse_args(args):
    def val(flag, default, cast=str):
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args):
                try:
                    return cast(args[i + 1])
                except ValueError:
                    pass
        return default
    return dict(
        look=val("--look", "studio"),
        cycles="--cycles" in args,
        samples=val("--samples", 0, int),
        draft="--draft" in args,
        frames=val("--frames", 96, int),
    )


def _set(ob, attr, v):
    try:
        setattr(ob, attr, v)
        return True
    except (AttributeError, TypeError, ValueError):
        return False


def _bsdf(m):
    return m.node_tree.nodes.get("Principled BSDF") if m and m.node_tree else None


def _inp(b, names, v):
    for n in names:
        if n in b.inputs:
            b.inputs[n].default_value = v
            return True
    return False


# ---------------------------------------------------------------------------
# R6 渲染参数
# ---------------------------------------------------------------------------
def _enable_gpu():
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return None
    for t in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = t
            prefs.get_devices()
        except (TypeError, AttributeError):
            continue
        devs = [d for d in prefs.devices if d.type == t]
        if devs:
            for d in prefs.devices:
                d.use = d.type == t
            return t
    return None


def setup_render(sc, cfg):
    r = sc.render
    if cfg["draft"]:
        r.resolution_x, r.resolution_y = 960, 720
    else:
        r.resolution_x, r.resolution_y = 1920, 1440
    r.resolution_percentage = 100
    if cfg["cycles"]:
        r.engine = "CYCLES"
        gpu = _enable_gpu()
        sc.cycles.device = "GPU" if gpu else "CPU"
        sc.cycles.samples = cfg["samples"] or (32 if cfg["draft"] else 256)
        _set(sc.cycles, "use_adaptive_sampling", True)
        _set(sc.cycles, "use_denoising", True)
        _set(sc.cycles, "max_bounces", 12)
        _set(sc.cycles, "transparent_max_bounces", 32)   # 半透明外壳多层叠加不发黑
        _set(sc.cycles, "transmission_bounces", 12)
        print(f"[WDH-1] Cycles {sc.cycles.device} {gpu or ''} {sc.cycles.samples} spp")
    else:
        e = sc.eevee
        _set(e, "taa_render_samples", cfg["samples"] or (16 if cfg["draft"] else 64))
        _set(e, "use_raytracing", True)
        _set(e, "use_gtao", True)
        _set(e, "use_shadows", True)
        _set(e, "shadow_ray_count", 3)
        _set(e, "shadow_step_count", 12)
        _set(e, "use_bloom", True)           # 4.1 及以前
        rto = getattr(e, "ray_tracing_options", None)
        if rto is not None:
            _set(rto, "resolution_scale", "1")
    vs = sc.view_settings
    _set(vs, "view_transform", "AgX")
    # 冒烟实测：五灯总功率下白壳 + 浅背景整体亮度约 200/255、对比度很低 → 降 1.2 档
    _set(vs, "exposure", -1.2)
    for lk in ("AgX - Medium High Contrast", "Medium High Contrast"):
        if _set(vs, "look", lk):
            break


def lights(sc):
    for nm in ("KeyLight", "FillLight", "RimLight"):
        ob = bpy.data.objects.get(nm)
        if ob:
            bpy.data.objects.remove(ob, do_unlink=True)
    tgt = bpy.data.objects["CameraTarget"]
    spec = (  # 名称, 位置, 功率 W, 尺寸 m, 颜色, 形状
        ("KeyLight", (3.2, -2.6, 3.6), 1400, 2.8, (1.0, 0.93, 0.85), "DISK"),
        ("FillLight", (-1.2, -3.4, 1.8), 350, 3.5, (0.80, 0.88, 1.0), "RECTANGLE"),
        ("RimLight", (-2.6, 2.4, 3.0), 900, 1.6, (0.85, 0.92, 1.0), "RECTANGLE"),
        ("TopLight", (0.2, 0.0, 4.5), 500, 2.5, (1.0, 1.0, 1.0), "DISK"),
        ("KickLight", (2.2, -0.8, 0.25), 180, 1.2, (1.0, 0.95, 0.9), "RECTANGLE"),
    )
    coll = bpy.data.collections["Scene"]
    for nm, loc, w, size, col, shape in spec:
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy, ld.color, ld.shape = w, col, shape
        ld.size = size
        if shape == "RECTANGLE":
            ld.size_y = size * 0.6
        ob = bpy.data.objects.new(nm, ld)
        coll.objects.link(ob)
        ob.location = loc
        c = ob.constraints.new("TRACK_TO")
        c.target, c.track_axis, c.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    w = sc.world
    bg = w.node_tree.nodes.get("Background") if w and w.node_tree else None
    if bg:
        bg.inputs[0].default_value = (0.025, 0.028, 0.035, 1.0)
    cam = bpy.data.objects.get("Camera")
    if cam:
        cam.data.dof.use_dof = True
        cam.data.dof.focus_object = tgt
        cam.data.dof.aperture_fstop = 5.6


# ---------------------------------------------------------------------------
# R7 程序化材质
# ---------------------------------------------------------------------------
def _brushed(m, rough, scale=(300.0, 300.0, 2.0)):
    b = _bsdf(m)
    if b is None:
        return
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.0
    nz.inputs["Detail"].default_value = 8.0
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = max(0.02, rough - 0.08)
    mr.inputs["To Max"].default_value = rough + 0.08
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    _inp(b, ["Anisotropic"], 0.5)


def _carbon(m):
    b = _bsdf(m)
    if b is None:
        return
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (400.0, 400.0, 400.0)
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(45))
    ck = nt.nodes.new("ShaderNodeTexChecker")
    ck.inputs["Color1"].default_value = (0.015, 0.015, 0.018, 1)
    ck.inputs["Color2"].default_value = (0.055, 0.055, 0.06, 1)
    ck.inputs["Scale"].default_value = 1.0
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], ck.inputs["Vector"])
    nt.links.new(ck.outputs["Color"], b.inputs["Base Color"])
    _inp(b, ["Coat Weight", "Coat"], 1.0)
    _inp(b, ["Coat Roughness"], 0.04)


def _pcb(m):
    b = _bsdf(m)
    if b is None:
        return
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    br = nt.nodes.new("ShaderNodeTexBrick")
    br.inputs["Color1"].default_value = (0.02, 0.28, 0.10, 1)
    br.inputs["Color2"].default_value = (0.03, 0.33, 0.12, 1)
    br.inputs["Mortar"].default_value = (0.85, 0.65, 0.25, 1)
    br.inputs["Scale"].default_value = 180.0
    br.inputs["Mortar Size"].default_value = 0.004
    nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
    nt.links.new(br.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(br.outputs["Fac"], b.inputs["Metallic"])


def upgrade_materials(MAT):
    for k, r in (("alu", 0.28), ("alu_dark", 0.36), ("shell_metal", 0.3),
                 ("steel", 0.2), ("steel_dark", 0.32)):
        if k in MAT:
            _brushed(MAT[k], r)
    if "carbon" in MAT:
        _carbon(MAT["carbon"])
    if "pcb" in MAT:
        _pcb(MAT["pcb"])
    b = _bsdf(MAT.get("shell"))
    if b:
        _inp(b, ["Coat Weight", "Coat"], 0.3)
        _inp(b, ["Coat Roughness"], 0.15)
    b = _bsdf(MAT.get("glass"))
    if b:
        _inp(b, ["Transmission Weight", "Transmission"], 1.0)
        _inp(b, ["IOR"], 1.49)
        _inp(b, ["Roughness"], 0.02)


# ---------------------------------------------------------------------------
# R8 场景
# ---------------------------------------------------------------------------
def _mat(B, key, col, metal=0.0, rough=0.5, emit=0.0):
    if key not in B.MAT:
        B.MAT[key] = B.make_mat(key, col, metal, rough, 1.0, emit)
    return B.MAT[key]


def _env(ob):
    ob["wdh_studio"] = True
    return ob


def studio_backdrop(B):
    """无缝影棚背景板：地面 → R1.5 圆弧 → 背墙，正对主相机。"""
    cam = bpy.data.objects["Camera"]
    ang = math.degrees(math.atan2(cam.location.y, cam.location.x))
    # 背景板压暗（0.16 → 0.045），让白色外壳从背景中跳出来
    p = B.Part("env_studio_backdrop", _mat(B, "env_backdrop", (0.045, 0.047, 0.052),
                                           0.0, 0.6), None, rot=(0, 0, ang), coll=ENV)
    prof = [(6.0, 0.0), (-1.5, 0.0)]
    for i in range(1, 13):
        a = math.radians(-90 - 90 * i / 12)
        prof.append((-1.5 + 1.5 * math.cos(a), 1.5 + 1.5 * math.sin(a)))
    prof.append((-3.0, 5.0))
    bm = p.bm
    rows = [[bm.verts.new((x, y, z)) for x, z in prof] for y in (-7.0, 7.0)]
    for i in range(len(prof) - 1):
        bm.faces.new((rows[0][i], rows[0][i + 1], rows[1][i + 1], rows[1][i]))
    _env(p.done(smooth=True))


def _shelf(B, name, loc, rot, bays, rng, depth=0.6, bay_w=1.2, height=2.2,
           levels=(0.12, 0.85, 1.58)):
    fr = B.helper(name, None, loc, (0, 0, rot))
    _env(fr)
    up = B.Part(name + "_uprights", _mat(B, "env_upright", (0.95, 0.35, 0.05), 0.3, 0.4),
                fr, coll=ENV)
    for i in range(bays + 1):
        for x in (0.0, depth):
            up.box((0.07, 0.07, height), loc=(x, i * bay_w, height / 2))
    _env(up.done(bevel=0.004))
    bm_ = B.Part(name + "_beams", _mat(B, "env_beam", (0.05, 0.2, 0.6), 0.3, 0.4),
                 fr, coll=ENV)
    dk = B.Part(name + "_decks", _mat(B, "env_deck", (0.6, 0.6, 0.62), 1.0, 0.35),
                fr, coll=ENV)
    for z in levels:
        for i in range(bays):
            yc = (i + 0.5) * bay_w
            for x in (0.0, depth):
                bm_.box((0.05, bay_w - 0.07, 0.1), loc=(x, yc, z))
            dk.box((depth, bay_w - 0.08, 0.015), loc=(depth / 2, yc, z + 0.058))
    _env(bm_.done(bevel=0.003))
    _env(dk.done())
    ct = B.Part(name + "_cartons", _mat(B, "env_carton", (0.55, 0.38, 0.22), 0.0, 0.85),
                fr, coll=ENV)
    tp = B.Part(name + "_tape", _mat(B, "env_tape", (0.78, 0.65, 0.45), 0.0, 0.4),
                fr, coll=ENV)
    to = B.Part(name + "_totes", _mat(B, "env_tote", (0.1, 0.3, 0.7), 0.0, 0.45),
                fr, coll=ENV)
    for li, z in enumerate(levels):
        z0 = z + 0.066
        for i in range(bays):
            y = i * bay_w + 0.06
            while True:
                w = rng.uniform(0.3, 0.45)
                if y + w > (i + 1) * bay_w - 0.06:
                    break
                d, h = rng.uniform(0.4, 0.55), rng.uniform(0.25, 0.4)
                c = (depth / 2 + rng.uniform(-0.03, 0.03), y + w / 2, z0 + h / 2)
                rz = rng.uniform(-4, 4)
                if li == 1:
                    to.box((d, w, h * 0.8), loc=(c[0], c[1], z0 + h * 0.4), rot=(0, 0, rz))
                else:
                    ct.box((d, w, h), loc=c, rot=(0, 0, rz))
                    tp.box((d + 0.002, 0.05, 0.002), loc=(c[0], c[1], z0 + h + 0.001),
                           rot=(0, 0, rz))
                y += w + rng.uniform(0.02, 0.06)
    _env(ct.done(bevel=0.004))
    _env(tp.done())
    _env(to.done(bevel=0.01))


def warehouse(B):
    rng = random.Random(7)
    _env(B.Part("env_floor", _mat(B, "env_epoxy", (0.30, 0.33, 0.32), 0.0, 0.3), None,
                coll=ENV).box((20, 20, 0.02), loc=(0, 0, -0.01)).done())
    ln = B.Part("env_floor_lines", _mat(B, "env_line", (0.95, 0.75, 0.05), 0.0, 0.5),
                None, coll=ENV)
    ln.box((6.0, 0.1, 0.002), loc=(0, -1.0, 0.001))
    ln.box((0.1, 3.3, 0.002), loc=(0.85, 0.7, 0.001))
    for sx in (-1, 1):                       # 停靠框四角 L 形标线
        for sy in (-1, 1):
            ln.box((0.2, 0.05, 0.002), loc=(sx * 0.5 - sx * 0.075, sy * 0.42, 0.001))
            ln.box((0.05, 0.2, 0.002), loc=(sx * 0.5, sy * 0.42 - sy * 0.075, 0.001))
    _env(ln.done())
    _shelf(B, "env_shelf_front", (1.05, -0.5, 0), 0, 2, rng)
    _shelf(B, "env_shelf_back", (-2.6, -2.4, 0), 0, 4, rng)
    pl = B.Part("env_pallet", _mat(B, "env_wood", (0.6, 0.45, 0.28), 0.0, 0.8), None,
                coll=ENV)
    for i in range(3):
        pl.box((1.2, 0.1, 0.1), loc=(-1.4, 2.4 - 0.35 + i * 0.35, 0.05))
    pl.box((1.2, 0.8, 0.025), loc=(-1.4, 2.4, 0.1125))
    _env(pl.done())
    st = B.Part("env_pallet_cartons", B.MAT["env_carton"], None, coll=ENV)
    for ix in range(3):
        for iy in range(2):
            for iz in range(3 - (ix == 2)):
                st.box((0.38, 0.38, 0.3),
                       loc=(-1.8 + ix * 0.4, 2.2 + iy * 0.4, 0.28 + iz * 0.305),
                       rot=(0, 0, rng.uniform(-2, 2)))
    _env(st.done(bevel=0.004))
    bo = B.Part("env_bollards", B.MAT["env_line"], None, coll=ENV)
    for x, y in ((0.9, -1.25), (-1.0, -2.0)):
        bo.cyl(0.07, 1.0, loc=(x, y, 0.5), seg=32)
    _env(bo.done(bevel=0.01))
    wall = B.Part("env_walls", _mat(B, "env_wall", (0.75, 0.76, 0.78), 0.0, 0.8), None,
                  coll=ENV)
    wall.box((0.2, 12.0, 6.0), loc=(-3.6, 0, 3.0))
    wall.box((12.0, 0.2, 6.0), loc=(0, 4.2, 3.0))
    _env(wall.done())
    pn = B.Part("env_ceiling_panels", _mat(B, "env_panel", (1.0, 0.98, 0.95), 0, 0.3, 6.0),
                None, coll=ENV)
    coll = bpy.data.collections[ENV]
    for x in (-2.0, 0.0, 2.0):
        for y in (-2.0, 0.0, 2.0):
            pn.box((1.2, 0.3, 0.03), loc=(x, y, 5.0))
            ld = bpy.data.lights.new(f"env_ceiling_light_{x}_{y}", "AREA")
            ld.energy, ld.shape, ld.size, ld.size_y = 250, "RECTANGLE", 1.2, 0.3
            lo = bpy.data.objects.new(ld.name, ld)
            coll.objects.link(lo)
            lo.location = (x, y, 4.98)
    _env(pn.done())


def apply(g, cfg):
    B = SimpleNamespace(**g)
    sc = bpy.context.scene
    upgrade_materials(B.MAT)
    setup_render(sc, cfg)
    lights(sc)
    floor = bpy.data.objects.get("floor")
    if cfg["look"] in ("studio", "warehouse", "lab", "retail", "hospital") and floor:
        floor.hide_render = floor.hide_viewport = True
    if cfg["look"] == "studio":
        studio_backdrop(B)
    elif cfg["look"] == "warehouse":
        warehouse(B)
    elif cfg["look"] in ("lab", "retail", "hospital"):      # R31
        import wdh1_showcase2 as s2
        if floor:
            floor.hide_render = floor.hide_viewport = True
        s2.apply_look(g, cfg["look"])
    print(f"[WDH-1] 画面: look={cfg['look']} engine={sc.render.engine} "
          f"{sc.render.resolution_x}x{sc.render.resolution_y}")


@contextmanager
def env_hidden():
    """三视图 / 剖视图：隐藏环境物体。"""
    c = bpy.data.collections.get(ENV)
    old = c.hide_render if c else None
    if c:
        c.hide_render = True
    try:
        yield
    finally:
        if c:
            c.hide_render = old


# ---------------------------------------------------------------------------
# R9 多机位 + 转台
# ---------------------------------------------------------------------------
SHOTS = (  # 名称, 目标物体, 目标偏移, 相机相对目标偏移, 镜头 mm, 光圈
    ("hero", "torso", (0, 0, -0.1), (2.2, -1.6, -0.55), 45, 4.0),
    ("hand", "arm_L_hand", (0, 0, -0.06), (0.26, 0.34, 0.06), 90, 2.8),
    ("head", "head", (0, 0, 0), (0.55, -0.22, 0.05), 85, 2.8),
    ("swerve", "swerve_FR", (0, 0, -0.1), (0.5, -0.55, 0.18), 60, 4.0),
    ("drive", "diff_R", (0, 0, 0), (0.45, -0.55, 0.12), 60, 4.0),
    ("drive", "mecanum_FR", (0, 0, -0.1), (0.5, -0.55, 0.18), 60, 4.0),
    ("legs", "leg_knee", (0, 0, 0), (0.9, -0.9, 0.1), 50, 4.0),
    ("back", "torso", (0, 0, -0.3), (-2.4, -0.9, 0.1), 45, 5.6),
    ("overview", "torso", (0, 0, -0.3), (2.6, -2.6, 2.4), 32, 8.0),
)


def _camera(name, loc, target, lens, fstop):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cam = bpy.data.objects.new(name, cd)
    bpy.data.collections["Scene"].objects.link(cam)
    cam.location = loc
    d = Vector(target) - Vector(loc)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cd.dof.use_dof = True
    cd.dof.focus_distance = d.length
    cd.dof.aperture_fstop = fstop
    cd.clip_start = 0.01
    return cam


def _render_still(cam, path):
    sc = bpy.context.scene
    old = sc.camera, sc.render.filepath
    sc.camera, sc.render.filepath = cam, path
    try:
        bpy.ops.render.render(write_still=True)
        return path
    except Exception as e:     # noqa: BLE001
        print(f"[WDH-1] 渲染失败 {path}: {e}")
        return None
    finally:
        sc.camera, sc.render.filepath = old


def render_shots(out_dir, cfg):
    bpy.context.view_layer.update()
    out, done = [], set()
    for nm, tgt, toff, coff, lens, fstop in SHOTS:
        ob = bpy.data.objects.get(tgt)
        if ob is None or nm in done:      # 变体没有该部件 / 同名机位已出图
            continue
        done.add(nm)
        t = ob.matrix_world.translation + Vector(toff)
        cam = _camera("Shot_" + nm, t + Vector(coff), t, lens, fstop)
        p = _render_still(cam, os.path.join(out_dir, f"WDH1_shot_{nm}.png"))
        if p:
            out.append(p)
        bpy.data.objects.remove(cam, do_unlink=True)
    return out


def _video_output(sc, path_mp4, png_dir):
    ims = sc.render.image_settings
    try:
        if hasattr(ims, "media_type"):
            ims.media_type = "VIDEO"
        ims.file_format = "FFMPEG"
        sc.render.ffmpeg.format = "MPEG4"
        sc.render.ffmpeg.codec = "H264"
        _set(sc.render.ffmpeg, "constant_rate_factor", "HIGH")
        return path_mp4
    except (TypeError, AttributeError):
        if hasattr(ims, "media_type"):
            _set(ims, "media_type", "IMAGE")
        ims.file_format = "PNG"
        os.makedirs(png_dir, exist_ok=True)
        return os.path.join(png_dir, "frame_")


def render_turntable(out_dir, cfg):
    sc = bpy.context.scene
    n = max(8, cfg["frames"])
    tgt = bpy.data.objects["CameraTarget"]
    pivot = bpy.data.objects.new("TurntablePivot", None)
    bpy.data.collections["Scene"].objects.link(pivot)
    cd = bpy.data.cameras.new("TurntableCam")
    cd.lens = 45
    cam = bpy.data.objects.new("TurntableCam", cd)
    bpy.data.collections["Scene"].objects.link(cam)
    cam.parent = pivot
    cam.location = (3.4, 0.0, 1.45)
    c = cam.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    for f in range(1, n + 1):          # 逐帧关键帧，避免插值 / 驱动器兼容问题
        pivot.rotation_euler = (0, 0, 2 * math.pi * (f - 1) / n)
        pivot.keyframe_insert("rotation_euler", index=2, frame=f)
    ims = sc.render.image_settings
    old = (ims.file_format, getattr(ims, "media_type", None), sc.render.filepath,
           sc.frame_start, sc.frame_end, sc.camera)
    sc.frame_start, sc.frame_end, sc.camera = 1, n, cam
    sc.render.filepath = _video_output(sc, os.path.join(out_dir, "WDH1_turntable.mp4"),
                                       os.path.join(out_dir, "turntable"))
    path = sc.render.filepath
    try:
        bpy.ops.render.render(animation=True)
    except Exception as e:     # noqa: BLE001
        print(f"[WDH-1] 转台渲染失败: {e}")
        path = None
    if old[1] is not None:
        _set(ims, "media_type", old[1])
    ims.file_format = old[0]
    sc.render.filepath, sc.frame_start, sc.frame_end, sc.camera = old[2:]
    sc.frame_set(1)
    bpy.data.objects.remove(cam, do_unlink=True)
    bpy.data.objects.remove(pivot, do_unlink=True)
    return path


# ---------------------------------------------------------------------------
# R11 关节模组剖切 / 爆炸特写
# ---------------------------------------------------------------------------
def _descendants(ob):
    out, stack = [], [ob]
    while stack:
        x = stack.pop()
        out.append(x)
        stack.extend(x.children)
    return out


def render_cutaway(g, out_dir, cfg, model="WJ-100"):
    B = SimpleNamespace(**g)
    R = B.ACT_MODELS[model][0]
    C = Vector((0.0, -8.0, 0.6))
    base = B.helper("showcase", None, tuple(C))
    B.actuator("showcase_act", base, model, axis="X")
    B.Part("showcase_pedestal", B.MAT["alu_dark"], base, coll="Scene") \
        .cyl(0.09, 0.02, loc=(0, 0, -R - 0.025), seg=64) \
        .box((0.05, 0.06, 0.016), loc=(0, 0, -R - 0.0075)) \
        .done(bevel=0.002)
    B.Part("showcase_floor", _mat(B, "env_backdrop", (0.16, 0.165, 0.175), 0.0, 0.55),
           base, coll="Scene").cyl(0.8, 0.005, loc=(0, 0, -R - 0.0375), seg=64).done()
    bpy.context.view_layer.update()
    show = set(_descendants(base))
    parts = [o for o in show if o.type == "MESH" and o.parent is not base]

    saved = {o.name: o.hide_render for o in bpy.data.objects}
    for o in bpy.data.objects:
        if o not in show:
            o.hide_render = True
    extra = []
    for nm, off, w in (("sc_key", (0.4, -0.5, 0.5), 80), ("sc_rim", (-0.5, 0.4, 0.3), 50),
                       ("sc_fill", (0.3, -0.2, -0.05), 20)):
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy, ld.size = w, 0.4
        lo = bpy.data.objects.new(nm, ld)
        bpy.data.collections["Scene"].objects.link(lo)
        lo.location = C + Vector(off)
        c = lo.constraints.new("TRACK_TO")
        c.target, c.track_axis, c.up_axis = base, "TRACK_NEGATIVE_Z", "UP_Y"
        extra.append(lo)

    # 1/4 剖切：切掉 y<C.y 且 z>C.z 的象限
    cut = bpy.data.objects.new("showcase_cutter", bpy.data.meshes.new("showcase_cutter"))
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=0.3)
    bm.to_mesh(cut.data)
    bm.free()
    bpy.data.collections["Scene"].objects.link(cut)
    cut.location = C + Vector((0, -0.15, 0.15))
    cut.hide_render, cut.display_type = True, "WIRE"
    mods = []
    for o in parts:
        md = o.modifiers.new("Cut", "BOOLEAN")
        md.operation, md.object = "DIFFERENCE", cut
        mods.append((o, md))
    out = []
    cam = _camera("sc_cam_cut", C + Vector((0.10, -0.30, 0.24)), C, 70, 4.0)
    extra.append(cam)
    p = _render_still(cam, os.path.join(out_dir, f"WDH1_cutaway_{model}.png"))
    out += [p] if p else []
    for o, md in mods:
        o.modifiers.remove(md)
    # 轴向爆炸：沿模组轴（frame 局部 Z）按零件中心外移
    for o in parts:
        vs = o.data.vertices
        if len(vs):
            cz = sum(v.co.z for v in vs) / len(vs)
            o.location.z += cz * 2.5
    cam2 = _camera("sc_cam_exp", C + Vector((0.05, -0.62, 0.22)), C, 50, 5.6)
    extra.append(cam2)
    p = _render_still(cam2, os.path.join(out_dir, f"WDH1_exploded_{model}.png"))
    out += [p] if p else []

    for o in list(show) + extra + [cut]:
        if o.name in bpy.data.objects:
            bpy.data.objects.remove(o, do_unlink=True)
    for nm, h in saved.items():
        ob = bpy.data.objects.get(nm)
        if ob:
            ob.hide_render = h
    return out
