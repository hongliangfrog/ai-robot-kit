"""由单一硬件描述生成下游模型（迭代 v42 ~ v47）：URDF、MJCF 片段、BOM 表、质量 / 惯量报告、Blender 场景 JSON。

    spec = HardwareSpec.load(...)
    to_urdf(spec)            # URDF 文本（ROS 2 / rviz / MoveIt / emb_core.urdf）
    to_bom_markdown(spec)    # 结构件与关键尺寸表
    mass_report(spec)        # 各部件质量、整机质心
    to_blender_json(spec)    # tools/blender/build_robot.py 读取的参数化几何（纯 JSON，Blender 内不需要本工程依赖）

纯字符串 / 字典生成，不依赖 MuJoCo / Blender。输出确定（同一描述两次生成逐字相同），可以 `--check`。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from emb_core.hardware import HardwareSpec, LinkShape

# ---------------------------------------------------------------- 通用


def _f(x: float) -> str:
    """稳定的数字格式（去掉 -0 与多余的 0，保证生成物逐字可复现）。"""
    v = round(float(x), 6)
    if v == 0:
        v = 0.0
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-") else "0"


def _xyz(v: Any) -> str:
    return " ".join(_f(c) for c in v)


def _inertia_xml(m: float, ixx: float, iyy: float, izz: float, com: Any = (0, 0, 0)) -> str:
    return (
        f'   <inertial><origin xyz="{_xyz(com)}" rpy="0 0 0"/><mass value="{_f(m)}"/>'
        f'<inertia ixx="{ixx:.3e}" ixy="0" ixz="0" iyy="{iyy:.3e}" iyz="0" izz="{izz:.3e}"/></inertial>'
    )


def _box_inertia(m: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def _cyl_inertia(m: float, r: float, h: float) -> tuple[float, float, float]:
    i = m * (3 * r * r + h * h) / 12
    return (i, i, m * r * r / 2)


def _sphere_inertia(m: float, r: float) -> tuple[float, float, float]:
    i = 2 * m * r * r / 5
    return (i, i, i)


def _geom_xml(tag: str, shape: str, origin: Any, rpy: Any, **dims: Any) -> str:
    if shape == "box":
        g = f'<box size="{_xyz(dims["size"])}"/>'
    elif shape == "cylinder":
        g = f'<cylinder radius="{_f(dims["radius"])}" length="{_f(dims["length"])}"/>'
    else:
        g = f'<sphere radius="{_f(dims["radius"])}"/>'
    return f'   <{tag}><origin xyz="{_xyz(origin)}" rpy="{_xyz(rpy)}"/><geometry>{g}</geometry></{tag}>'


def _link_xml(
    name: str,
    shape: str | None = None,
    origin: Any = (0, 0, 0),
    rpy: Any = (0, 0, 0),
    mass: float = 0.0,
    inertia: tuple[float, float, float] | None = None,
    com: Any = None,
    **dims: Any,
) -> str:
    lines = [f'  <link name="{name}">']
    if shape is not None:
        lines += [
            _geom_xml("visual", shape, origin, rpy, **dims),
            _geom_xml("collision", shape, origin, rpy, **dims),
        ]
    if mass > 0 and inertia is not None:
        lines.append(_inertia_xml(mass, *inertia, com=origin if com is None else com))
    lines.append("  </link>")
    return "\n".join(lines)


def _joint_xml(
    name: str,
    typ: str,
    parent: str,
    child: str,
    xyz: Any,
    rpy: Any = (0, 0, 0),
    axis: Any = None,
    limit: tuple[float, float, float, float] | None = None,
) -> str:
    s = [
        f'  <joint name="{name}" type="{typ}">',
        f'   <parent link="{parent}"/>',
        f'   <child link="{child}"/>',
        f'   <origin xyz="{_xyz(xyz)}" rpy="{_xyz(rpy)}"/>',
    ]
    if axis is not None:
        s.append(f'   <axis xyz="{_xyz(axis)}"/>')
    if limit is not None:
        lo, hi, eff, vel = limit
        s.append(
            f'   <limit lower="{_f(lo)}" upper="{_f(hi)}" effort="{_f(eff)}" velocity="{_f(vel)}"/>'
        )
    s.append("  </joint>")
    return "\n".join(s)


def _capsule_as_cylinder(ls: LinkShape) -> tuple[Any, Any, float]:
    """胶囊（from → to）→ URDF 圆柱：中点、沿轴方向的 rpy、长度（URDF 没有胶囊）。"""
    a, b = np.asarray(ls.frm, float), np.asarray(ls.to, float)
    d = b - a
    L = float(np.linalg.norm(d))
    u = d / L if L > 1e-12 else np.array([0.0, 0.0, 1.0])
    pitch = math.atan2(math.hypot(u[0], u[1]), u[2])  # z 轴转到 u：先绕 y 转 pitch，再绕 z 转 yaw
    yaw = math.atan2(u[1], u[0])
    return tuple((a + b) / 2), (0.0, pitch, yaw), L + 2 * ls.radius_m


# ---------------------------------------------------------------- URDF


def to_urdf(spec: HardwareSpec) -> str:
    r = spec.raw
    b, t, h, a = r["base"], r["torso"], r["head"], r["arms"]
    out = [
        '<?xml version="1.0"?>',
        f"<!-- 由 tools/hw_gen.py 从 {spec.source or 'configs/hardware'}（revision {spec.revision}）生成，不要手工修改 -->",
        f'<robot name="{spec.name}">',
    ]
    # 底盘
    hz = float(b["height_m"])
    zc = float(b["shell_z_m"]) + hz / 2
    out.append(
        _link_xml(
            "base_link",
            "cylinder",
            (0, 0, zc),
            mass=float(b["mass_kg"]),
            inertia=_cyl_inertia(float(b["mass_kg"]), float(b["radius_m"]), hz),
            radius=float(b["radius_m"]),
            length=hz,
        )
    )
    # 轮子（固定连杆：底盘运动学由驱动器负责，URDF 只做显示 / 碰撞）
    wh = b["wheel"]
    wangles = wh["angles_deg"] if spec.base_kind == "omni3" else [90, 270]
    for i, ang in enumerate(wangles):
        th = math.radians(float(ang))
        name = f"wheel_{i}"
        out.append(
            _link_xml(
                name,
                "cylinder",
                (0, 0, 0),
                (math.pi / 2, 0, 0),
                float(wh["mass_kg"]),
                _cyl_inertia(float(wh["mass_kg"]), float(wh["radius_m"]), float(wh["width_m"])),
                radius=float(wh["radius_m"]),
                length=float(wh["width_m"]),
            )
        )
        cr = float(wh["center_radius_m"])
        out.append(
            _joint_xml(
                f"{name}_mount",
                "fixed",
                "base_link",
                name,
                (cr * math.cos(th), cr * math.sin(th), float(wh["radius_m"])),
                (0, 0, th - math.pi / 2),
            )
        )
    # 激光
    ld = b["lidar"]
    out.append(_link_xml(ld.get("frame", "laser")))
    out.append(
        _joint_xml(
            "laser_mount",
            "fixed",
            "base_link",
            ld.get("frame", "laser"),
            (ld["x_m"], ld["y_m"], ld["z_m"]),
            (0, 0, ld.get("yaw_rad", 0.0)),
        )
    )
    # 躯干
    sx, sy, sz = (float(v) for v in t["size_m"])
    out.append(
        _link_xml(
            "torso",
            "box",
            (float(t["offset_x_m"]), 0, sz / 2),
            mass=float(t["mass_kg"]),
            inertia=_box_inertia(float(t["mass_kg"]), sx, sy, sz),
            size=(sx, sy, sz),
        )
    )
    out.append(
        _joint_xml("torso_mount", "fixed", "base_link", "torso", (0, 0, float(t["mount_z_m"])))
    )
    # 头部（颈 + 球壳）与相机光学系（REP-103：光学系 z 前、x 右、y 下）
    sh = h["shell"]
    out.append(
        _link_xml(
            "head",
            "sphere",
            (0, 0, float(sh["z_m"])),
            mass=float(sh["mass_kg"]) + float(h["neck"]["mass_kg"]),
            inertia=_sphere_inertia(float(sh["mass_kg"]), float(sh["radius_m"])),
            radius=float(sh["radius_m"]),
        )
    )
    out.append(_joint_xml("head_mount", "fixed", "torso", "head", h["mount"]))
    cam = h["camera"]
    pitch = math.radians(float(cam["pitch_down_deg"]))
    out.append(_link_xml(cam["frame"]))
    out.append(
        _joint_xml(
            f"{cam['frame']}_mount", "fixed", "head", cam["frame"], cam["pos"], (0, pitch, 0)
        )
    )
    optical = f"{cam['frame']}_optical"
    out.append(_link_xml(optical))
    out.append(
        _joint_xml(
            f"{optical}_mount",
            "fixed",
            cam["frame"],
            optical,
            (0, 0, 0),
            (-math.pi / 2, 0, -math.pi / 2),
        )
    )
    # 双臂
    ab = a["base"]
    g = a["gripper"]
    for side in spec.arm_sides:
        base = f"{side}_base"
        out.append(
            _link_xml(
                base,
                "cylinder",
                (0, 0, float(ab["height_m"]) / 2),
                mass=float(ab["mass_kg"]),
                inertia=_cyl_inertia(
                    float(ab["mass_kg"]), float(ab["radius_m"]), float(ab["height_m"])
                ),
                radius=float(ab["radius_m"]),
                length=float(ab["height_m"]),
            )
        )
        out.append(_joint_xml(f"{base}_mount", "fixed", "base_link", base, spec.arm_mount(side)))
        parent = base
        for j in spec.arm_joints:
            link = f"{side}_{j.name}_link"
            ls = spec.arm_links.get(j.name)
            if ls is None:
                out.append(_link_xml(link))
            elif ls.shape == "capsule":
                o, rpy, L = _capsule_as_cylinder(ls)
                out.append(
                    _link_xml(
                        link,
                        "cylinder",
                        o,
                        rpy,
                        ls.mass_kg,
                        ls.inertia_diag(),
                        com=o,
                        radius=ls.radius_m,
                        length=L,
                    )
                )
            elif ls.shape == "box":
                out.append(
                    _link_xml(
                        link,
                        "box",
                        ls.center,
                        mass=ls.mass_kg,
                        inertia=ls.inertia_diag(),
                        size=ls.size_m,
                    )
                )
            else:
                out.append(
                    _link_xml(
                        link,
                        "cylinder",
                        ls.com,
                        mass=ls.mass_kg,
                        inertia=ls.inertia_diag(),
                        radius=ls.radius_m,
                        length=ls.length_m,
                    )
                )
            out.append(
                _joint_xml(
                    f"{side}_{j.name}",
                    "revolute",
                    parent,
                    link,
                    j.origin,
                    axis=j.axis,
                    limit=(j.lower, j.upper, j.effort, j.velocity),
                )
            )
            parent = link
        out.append(_link_xml(f"{side}_tcp"))
        out.append(_joint_xml(f"{side}_tcp_mount", "fixed", parent, f"{side}_tcp", a["tcp"]))
        out.append(_link_xml(f"{side}_gripper_link"))
        lo, hi = (float(v) for v in g["limit"])
        out.append(
            _joint_xml(
                f"{side}_{g['joint']}",
                "revolute",
                parent,
                f"{side}_gripper_link",
                (0.02, 0, 0),
                axis=(1, 0, 0),
                limit=(lo, hi, float(g["effort_n"]), 3.0),
            )
        )
        wc = a["wrist_camera"]
        out.append(_link_xml(f"{side}_{wc['frame']}"))
        out.append(
            _joint_xml(
                f"{side}_{wc['frame']}_mount", "fixed", parent, f"{side}_{wc['frame']}", wc["pos"]
            )
        )
    out.append("</robot>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- 质量报告（v44）


def mass_report(spec: HardwareSpec) -> dict[str, Any]:
    """各部件质量与整机质心（底盘系，零位收拢姿态的近似：臂按零位直伸算，偏保守）。"""
    r = spec.raw
    b, t, h, a = r["base"], r["torso"], r["head"], r["arms"]
    parts: list[tuple[str, float, np.ndarray]] = []
    parts.append(
        (
            "底盘",
            float(b["mass_kg"]),
            np.array([0, 0, float(b["shell_z_m"]) + float(b["height_m"]) / 2]),
        )
    )
    wangles = b["wheel"]["angles_deg"] if spec.base_kind == "omni3" else [90, 270]
    for i, ang in enumerate(wangles):
        th = math.radians(float(ang))
        cr = float(b["wheel"]["center_radius_m"])
        parts.append(
            (
                f"轮 {i}",
                float(b["wheel"]["mass_kg"]),
                np.array([cr * math.cos(th), cr * math.sin(th), float(b["wheel"]["radius_m"])]),
            )
        )
    if b.get("bumper"):
        parts.append(
            ("防撞条", float(b["bumper"]["mass_kg"]), np.array([0, 0, float(b["bumper"]["z_m"])]))
        )
    tz = float(t["mount_z_m"])
    parts.append(
        (
            "躯干",
            float(t["mass_kg"]),
            np.array([float(t["offset_x_m"]), 0, tz + float(t["size_m"][2]) / 2]),
        )
    )
    hm = np.asarray(h["mount"], float) + np.array([0, 0, tz])
    parts.append(
        (
            "头部",
            float(h["neck"]["mass_kg"]) + float(h["shell"]["mass_kg"]),
            hm + np.array([0, 0, float(h["shell"]["z_m"])]),
        )
    )
    for side in spec.arm_sides:
        m0 = np.asarray(spec.arm_mount(side), float)
        parts.append(
            (
                f"{side} 臂基座",
                float(a["base"]["mass_kg"]),
                m0 + np.array([0, 0, float(a["base"]["height_m"]) / 2]),
            )
        )
        acc = m0.copy()
        for j in spec.arm_joints:
            acc = acc + np.asarray(j.origin, float)
            ls = spec.arm_links.get(j.name)
            if ls is not None:
                parts.append((f"{side} {j.name}", ls.mass_kg, acc + np.asarray(ls.com, float)))
    total = sum(m for _, m, _ in parts)
    com = sum((m * p for _, m, p in parts), np.zeros(3)) / total
    return {
        "revision": spec.revision,
        "total_mass_kg": round(total, 3),
        "com_m": [round(float(c), 4) for c in com],
        "com_height_ratio": round(float(com[2]) / spec.top_z_m, 3),
        "tip_over_margin_m": round(
            float(r["base"]["wheel"]["center_radius_m"]) - float(np.hypot(com[0], com[1])), 4
        ),
        "parts": [
            {"name": n, "mass_kg": round(m, 4), "pos_m": [round(float(c), 4) for c in p]}
            for n, m, p in parts
        ],
    }


def static_tip_accel_limit(spec: HardwareSpec) -> float:
    """静态防倾覆加速度上限（m/s²）：a_max = g · 支撑半径 / 质心高度（v44，给速度平滑器 max_decel 做上限）。

    支撑多边形用轮心圆的内切半径近似（omni3：cr · cos 60°；diff：cr，另一方向靠万向轮，取保守值 cr · 0.5）。
    """
    rep = mass_report(spec)
    cr = float(spec.raw["base"]["wheel"]["center_radius_m"])
    support = cr * 0.5
    h = max(1e-3, float(rep["com_m"][2]))
    return 9.81 * max(0.0, support - math.hypot(rep["com_m"][0], rep["com_m"][1])) / h


# ---------------------------------------------------------------- BOM 表（v45）


def _arm_layout(spec: HardwareSpec) -> str:
    """BOM 的手臂布局描述：双臂沿用"基座高 / 左右间距"的写法（生成物不变），其他构型列出各臂安装位置。"""
    a = spec.raw["arms"]
    if not a.get("mounts"):
        return f"基座高 {a['mount_z_m']} m，左右间距 {2 * float(a['mount_y_m'])} m"
    return "；".join(f"{s} 臂基座 {list(spec.arm_mount(s))} m" for s in spec.arm_sides)


def to_bom_markdown(spec: HardwareSpec) -> str:
    r = spec.raw
    b, a, bat, lim = r["base"], r["arms"], r.get("battery", {}), r["limits"]
    rep = mass_report(spec)
    lines = [
        f"# {spec.name} 结构与关键尺寸（revision {spec.revision}）",
        "",
        f"由 `tools/hw_gen.py bom` 从 `{spec.source or 'configs/hardware'}` 生成，不要手工修改。选型与采购见 "
        "`docs/hardware/wheeled_humanoid_bom.md`。",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 底盘 | {b['kind']}，外廓半径 {b['radius_m']} m，壳体高 {b['height_m']} m，{b['mass_kg']} kg |",
        f"| 轮 | 半径 {b['wheel']['radius_m']} m，轮心半径 {b['wheel']['center_radius_m']} m |",
        f"| 激光 | 安装高度 {b['lidar']['z_m']} m（坐标系 `{b['lidar'].get('frame', 'laser')}`） |",
        f"| 头部相机 | 视场 {r['head']['camera']['fovy_deg']}°，下俯 {r['head']['camera']['pitch_down_deg']}°，"
        f"{r['head']['camera']['width']}×{r['head']['camera']['height']} |",
        f"| 手臂 | {a['model']} × {len(spec.arm_sides)}，{len(spec.arm_joints)} 自由度 + 夹爪，"
        + _arm_layout(spec)
        + f"，最大伸展约 {spec.arm_reach_m():.2f} m，额定负载 {a.get('payload_kg', '?')} kg |",
        f"| 夹爪 | 最大开口 {a['gripper']['max_opening_m']} m，夹持力 {a['gripper']['effort_n']} N |",
        f"| 电池 | {bat.get('chemistry', '?')}，{bat.get('nominal_v', '?')} V，{bat.get('capacity_wh', '?')} Wh |",
        f"| 整机 | 高 {spec.top_z_m:.2f} m，质量 {rep['total_mass_kg']} kg，质心 {rep['com_m']} m |",
        f"| 限值 | 线速度 ≤ {lim['base_max_linear_m_s']} m/s，角速度 ≤ {lim['base_max_angular_rad_s']} rad/s，"
        f"加速度 ≤ {lim['base_max_accel_m_s2']} m/s²（静态防倾覆上限约 {static_tip_accel_limit(spec):.2f} m/s²） |",
        "",
        "## 手臂关节",
        "",
        "| 关节 | 轴 | 下限 (rad) | 上限 (rad) | 速度 (rad/s) | 力矩 (N·m) |",
        "|---|---|---|---|---|---|",
    ]
    for j in spec.arm_joints:
        lines.append(
            f"| {j.name} | {list(j.axis)} | {j.lower} | {j.upper} | {j.velocity} | {j.effort} |"
        )
    lines += ["", "## 部件质量", "", "| 部件 | 质量 (kg) | 质心 (m，底盘系) |", "|---|---|---|"]
    lines += [f"| {p['name']} | {p['mass_kg']} | {p['pos_m']} |" for p in rep["parts"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- Blender 参数（v46）


def to_blender_json(spec: HardwareSpec) -> dict[str, Any]:
    """Blender 生成脚本读取的几何清单（世界系 = 底盘系，零位姿态）：每个部件一个图元。

    Blender 脚本只需要 bpy，不 import 本工程；几何全部在这里算好（位置、朝向、尺寸、颜色）。
    """
    r = spec.raw
    b, t, h, a = r["base"], r["torso"], r["head"], r["arms"]
    prims: list[dict[str, Any]] = []

    def add(
        name: str,
        kind: str,
        loc: Any,
        dims: Any,
        rot: Any = (0, 0, 0),
        color: str = "shell",
        parent: str = "",
    ) -> None:
        prims.append(
            {
                "name": name,
                "kind": kind,
                "location": [round(float(v), 6) for v in loc],
                "rotation_euler": [round(float(v), 6) for v in rot],
                "dimensions": [round(float(v), 6) for v in dims],
                "material": color,
                "parent": parent,
            }
        )

    R, H = float(b["radius_m"]), float(b["height_m"])
    add(
        "chassis",
        "cylinder",
        (0, 0, float(b["shell_z_m"]) + H / 2),
        (2 * R, 2 * R, H),
        color="dark",
    )
    if b.get("bumper"):
        br = float(b["bumper"]["radius_m"])
        add(
            "bumper",
            "cylinder",
            (0, 0, float(b["bumper"]["z_m"])),
            (2 * br, 2 * br, float(b["bumper"]["height_m"])),
            color="rubber",
        )
    wangles = b["wheel"]["angles_deg"] if spec.base_kind == "omni3" else [90, 270]
    for i, ang in enumerate(wangles):
        th = math.radians(float(ang))
        cr, wr, ww = (
            float(b["wheel"]["center_radius_m"]),
            float(b["wheel"]["radius_m"]),
            float(b["wheel"]["width_m"]),
        )
        add(
            f"wheel_{i}",
            "cylinder",
            (cr * math.cos(th), cr * math.sin(th), wr),
            (2 * wr, 2 * wr, ww),
            (math.pi / 2, 0, th - math.pi / 2),
            color="rubber",
        )
    ld = b["lidar"]
    add("lidar", "cylinder", (ld["x_m"], ld["y_m"], ld["z_m"]), (0.07, 0.07, 0.04), color="black")
    tz = float(t["mount_z_m"])
    sx, sy, sz = (float(v) for v in t["size_m"])
    add("torso", "box", (float(t["offset_x_m"]), 0, tz + sz / 2), (sx, sy, sz))
    hm = np.asarray(h["mount"], float) + np.array([0, 0, tz])
    add(
        "neck",
        "cylinder",
        hm + np.array([0, 0, float(h["neck"]["height_m"]) / 2]),
        (2 * float(h["neck"]["radius_m"]),) * 2 + (float(h["neck"]["height_m"]),),
    )
    sr = float(h["shell"]["radius_m"])
    add(
        "head",
        "sphere",
        hm + np.array([0, 0, float(h["shell"]["z_m"])]),
        (2 * sr,) * 3,
        color="white",
    )
    cp, pitch = spec.head_camera_pose()
    add("head_camera", "box", cp, (0.025, 0.09, 0.025), (0, pitch, 0), color="black")
    for side in spec.arm_sides:
        m0 = np.asarray(spec.arm_mount(side), float)
        ab = a["base"]
        add(
            f"{side}_arm_base",
            "cylinder",
            m0 + np.array([0, 0, float(ab["height_m"]) / 2]),
            (2 * float(ab["radius_m"]),) * 2 + (float(ab["height_m"]),),
            color="arm",
        )
        acc = m0.copy()
        for j in spec.arm_joints:
            acc = acc + np.asarray(j.origin, float)
            ls = spec.arm_links.get(j.name)
            if ls is None:
                continue
            nm = f"{side}_{j.name}"
            if ls.shape == "capsule":
                o, rpy, L = _capsule_as_cylinder(ls)
                add(
                    nm,
                    "cylinder",
                    acc + np.asarray(o, float),
                    (2 * ls.radius_m, 2 * ls.radius_m, L),
                    rpy,
                    color="arm",
                )
            elif ls.shape == "box":
                add(nm, "box", acc + np.asarray(ls.center, float), ls.size_m, color="arm")
            else:
                add(
                    nm,
                    "cylinder",
                    acc + np.asarray(ls.com, float),
                    (2 * ls.radius_m, 2 * ls.radius_m, ls.length_m),
                    color="arm",
                )
        tcp = acc + np.asarray(a["tcp"], float)
        g = a["gripper"]
        for s_, sign in (("l", 1), ("r", -1)):
            add(
                f"{side}_finger_{s_}",
                "box",
                tcp + np.array([-0.012, sign * float(g["max_opening_m"]) / 4, 0]),
                (0.045, 0.008, 0.024),
                color="black",
            )
    return {
        "name": spec.name,
        "revision": spec.revision,
        "units": "m",
        "materials": {
            "shell": [0.85, 0.87, 0.9],
            "dark": [0.25, 0.27, 0.3],
            "rubber": [0.1, 0.1, 0.1],
            "black": [0.05, 0.05, 0.08],
            "white": [0.95, 0.95, 0.97],
            "arm": [0.9, 0.9, 0.9],
        },
        "primitives": prims,
    }
