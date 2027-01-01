#!/usr/bin/env python3
"""生成轮式人形机器人 MJCF（ADR-0020）：全向底盘 + 躯干 + 头部相机 + SO-101 近似臂（双臂或单臂）。

    python3 tools/build_wheeled_humanoid.py [--out assets/robots/wheeled_humanoid/wheeled_humanoid.xml]
    python3 tools/build_wheeled_humanoid.py --variant single_arm   # 轮式单臂（ADR-0029）

机械臂直接取自 `assets/robots/so101/so101_approx.xml`（已验证的连杆与平行夹爪），按 `left_` / `right_`
前缀复制两份，因此单臂上验证过的运动学链 `configs/robot/chains/sim_so101.yaml` 两条臂都能用。
只依赖标准库。改了这里的尺寸要同步 `configs/nav/living_room.yaml` 中的底盘半径和机械臂安装位置。

结构与命名：

- `chassis`：3 个关节 `base_x` / `base_y`（世界系平移）+ `base_yaw`（绕 z），由速度执行器驱动，
  等效于全向轮底盘的速度接口；圆柱底盘半径 0.25 m、高 0.32 m。
- `torso`：固定在底盘上；`head` 上有 `head_cam`（前视、下俯 35°）。
- 机械臂基座 `left_base` / `right_base`：底盘坐标系 (0.10, ±0.16, 0.84)，肩部在底盘圆内，x 朝前，y 朝左。
- 自碰撞：机器人几何 contype=2 / conaffinity=1，彼此不碰撞，与场景（1 / 1）和物体正常碰撞。
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARM_TEMPLATE = ROOT / "assets" / "robots" / "so101" / "so101_approx.xml"
DEFAULT_OUT = ROOT / "assets" / "robots" / "wheeled_humanoid" / "wheeled_humanoid.xml"

# 底盘坐标系中的机械臂安装位姿（与 configs/nav/living_room.yaml 的 arm_mounts 一致）
# 肩部在底盘圆内（半径 hypot(0.10, 0.16) = 0.19 m < 0.25 m）：收拢后整机投影不超出底盘，导航膨胀半径能覆盖手臂
ARM_MOUNTS = {"left": (0.10, 0.16, 0.84), "right": (0.10, -0.16, 0.84)}
# 变体（ADR-0029）：名字 → (模型名, 臂安装位姿, 默认输出)。单臂装在原右臂位置（底盘系 y = −0.16），
# 臂的运动学、夹爪、肩部支架与双臂版完全一致，双臂上验证过的可达性 / 停靠微调可以直接对照。
VARIANTS = {
    "dual_arm": ("wheeled_humanoid", ARM_MOUNTS, DEFAULT_OUT),
    "single_arm": (
        "wheeled_single_arm",
        {"arm": (0.10, -0.16, 0.84)},
        ROOT / "assets" / "robots" / "wheeled_single_arm" / "wheeled_single_arm.xml",
    ),
}
CHASSIS_RADIUS_M = 0.25
NAME_ATTRS = ("name", "joint", "joint1", "joint2", "site", "body", "tendon")


def _prefix(el: ET.Element, p: str) -> None:
    for node in el.iter():
        for a in NAME_ATTRS:
            v = node.get(a)
            if v:
                node.set(a, p + v)


def _robot_contacts(el: ET.Element) -> None:
    """机器人几何：与场景碰撞、彼此不碰撞（显式 contype=0 的保持不参与碰撞）。"""
    for g in el.iter("geom"):
        if g.get("contype") == "0":
            continue
        g.set("contype", "2")
        g.set("conaffinity", "1")


def _sub(parent: ET.Element, tag: str, **attrs: str) -> ET.Element:
    return ET.SubElement(parent, tag, {k.rstrip("_"): v for k, v in attrs.items()})


def build(
    model: str = "wheeled_humanoid", mounts: dict[str, tuple[float, float, float]] | None = None
) -> ET.Element:
    mounts = ARM_MOUNTS if mounts is None else mounts
    tpl = ET.parse(ARM_TEMPLATE).getroot()
    arm_base = tpl.find("worldbody/body[@name='base']")
    arm_actuators = tpl.find("actuator")
    arm_equality = tpl.find("equality")
    arm_default = tpl.find("default")
    assert arm_base is not None and arm_actuators is not None and arm_default is not None

    mj = ET.Element("mujoco", {"model": model})
    _sub(mj, "compiler", angle="radian", autolimits="true")
    _sub(mj, "option", timestep="0.002", integrator="implicitfast")
    default = copy.deepcopy(arm_default)
    base_cls = _sub(default, "default", class_="humanoid_body")
    _sub(base_cls, "geom", rgba="0.85 0.87 0.9 1", condim="3")
    mj.append(default)

    wb = _sub(mj, "worldbody")
    chassis = _sub(wb, "body", name="chassis", pos="0 0 0")
    # 全向底盘：两个世界系平移 + 偏航（顺序决定了平移在世界系、偏航在其后）
    _sub(chassis, "joint", name="base_x", type="slide", axis="1 0 0", damping="5", armature="1")
    _sub(chassis, "joint", name="base_y", type="slide", axis="0 1 0", damping="5", armature="1")
    _sub(chassis, "joint", name="base_yaw", type="hinge", axis="0 0 1", damping="2", armature="0.5")
    _sub(
        chassis,
        "geom",
        name="chassis_shell",
        class_="humanoid_body",
        type="cylinder",
        size=f"{CHASSIS_RADIUS_M} 0.15",
        pos="0 0 0.17",
        mass="25",
        rgba="0.25 0.27 0.3 1",
    )
    _sub(
        chassis,
        "geom",
        name="chassis_bumper",
        class_="humanoid_body",
        type="cylinder",
        size=f"{CHASSIS_RADIUS_M + 0.005} 0.02",
        pos="0 0 0.06",
        mass="0.5",
        rgba="0.1 0.1 0.1 1",
    )
    # 三个全向轮（只可见；底盘运动由关节速度执行器实现）
    for i in range(3):
        a = math.radians(90 + 120 * i)
        ca, sa = math.cos(a), math.sin(a)
        # 全向轮的轮轴沿径向
        _sub(
            chassis,
            "geom",
            type="cylinder",
            size="0.05 0.02",
            pos=f"{0.19 * ca:.4f} {0.19 * sa:.4f} 0.05",
            zaxis=f"{ca:.5f} {sa:.5f} 0",
            contype="0",
            conaffinity="0",
            mass="0.3",
            rgba="0.15 0.15 0.15 1",
        )
    _sub(chassis, "site", name="base_center", pos="0 0 0.33", size="0.01", rgba="0 1 0 1")
    # 朝向标记（前方）
    _sub(
        chassis,
        "geom",
        type="box",
        size="0.03 0.08 0.005",
        pos="0.2 0 0.325",
        contype="0",
        conaffinity="0",
        mass="0.01",
        rgba="0.9 0.5 0.1 1",
    )

    torso = _sub(chassis, "body", name="torso", pos="0 0 0.32")
    _sub(
        torso,
        "geom",
        name="torso_shell",
        class_="humanoid_body",
        type="box",
        size="0.07 0.12 0.32",
        pos="-0.03 0 0.32",
        mass="8",
    )
    # 肩部支架：躯干前侧到机械臂基座
    for side, (mx, my, mz) in mounts.items():
        _sub(
            torso,
            "geom",
            name=f"{side}_shoulder_pod",
            class_="humanoid_body",
            type="box",
            size="0.03 0.035 0.02",
            pos=f"{mx - 0.03:.3f} {my:.3f} {mz - 0.32 - 0.02:.3f}",
            mass="0.3",
        )
    head = _sub(torso, "body", name="head", pos="-0.02 0 0.66")
    _sub(
        head,
        "geom",
        type="cylinder",
        size="0.03 0.04",
        pos="0 0 0.04",
        class_="humanoid_body",
        mass="0.2",
    )
    _sub(
        head,
        "geom",
        name="head_shell",
        type="sphere",
        size="0.09",
        pos="0 0 0.16",
        class_="humanoid_body",
        mass="1.0",
        rgba="0.95 0.95 0.97 1",
    )
    _sub(
        head,
        "geom",
        type="box",
        size="0.01 0.06 0.02",
        pos="0.085 0 0.17",
        contype="0",
        conaffinity="0",
        mass="0.01",
        rgba="0.05 0.05 0.08 1",
    )
    th = math.radians(35.0)
    _sub(
        head,
        "camera",
        name="head_cam",
        pos="0.09 0 0.17",
        xyaxes=f"0 -1 0 {math.sin(th):.5f} 0 {math.cos(th):.5f}",
        fovy="75",
    )

    # 机械臂（双臂 left_ / right_；单臂 arm_）
    for side, (mx, my, mz) in mounts.items():
        arm = copy.deepcopy(arm_base)
        arm.set("pos", f"{mx} {my} {mz}")
        _prefix(arm, f"{side}_")
        _robot_contacts(arm)
        chassis.append(arm)
    _robot_contacts(chassis)

    act = _sub(mj, "actuator")
    # 底盘速度执行器：ctrl 为世界系平移速度（m/s）与偏航角速度（rad/s），由 MujocoBase 换算
    _sub(
        act,
        "velocity",
        name="base_x",
        joint="base_x",
        kv="800",
        forcerange="-400 400",
        ctrlrange="-1 1",
    )
    _sub(
        act,
        "velocity",
        name="base_y",
        joint="base_y",
        kv="800",
        forcerange="-400 400",
        ctrlrange="-1 1",
    )
    _sub(
        act,
        "velocity",
        name="base_yaw",
        joint="base_yaw",
        kv="120",
        forcerange="-150 150",
        ctrlrange="-2 2",
    )
    for side in mounts:
        block = copy.deepcopy(arm_actuators)
        _prefix(block, f"{side}_")
        for a in block:
            act.append(a)
    if arm_equality is not None:
        eq = _sub(mj, "equality")
        for side in mounts:
            block = copy.deepcopy(arm_equality)
            _prefix(block, f"{side}_")
            for e in block:
                eq.append(e)
    ET.indent(mj, space=" ")
    return mj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="dual_arm")
    ap.add_argument("--out", default=None, help="默认按变体：assets/robots/<模型名>/<模型名>.xml")
    a = ap.parse_args(argv)
    model, mounts, default_out = VARIANTS[a.variant]
    out = Path(a.out) if a.out else default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    prefixes = " / ".join(f"{k}_" for k in mounts)
    header = (
        "<!-- 由 tools/build_wheeled_humanoid.py 生成，不要手工修改（ADR-0020）。\n"
        f"     机械臂取自 assets/robots/so101/so101_approx.xml，按 {prefixes} 前缀复制。 -->\n"
    )
    xml = ET.tostring(build(model, mounts), encoding="unicode")
    out.write_text(header + xml + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
