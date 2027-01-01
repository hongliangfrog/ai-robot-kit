#!/usr/bin/env python3
"""由 SO-101 官方 URDF 生成本项目约定下的运动学链 `configs/robot/chains/so101_arm.yaml`（ADR-0029）。

    python3 tools/so101_chain_from_urdf.py                       # 生成并打印与旧链的差异
    python3 tools/so101_chain_from_urdf.py --check               # 只检查提交的链是否与 URDF 一致（测试用）

官方 URDF（`assets/robots/so101/official/so101_new_calib.urdf`，TheRobotStudio/SO-ARM100，Apache-2.0）的零位是
"上臂竖直、前臂水平"，转轴方向也与本项目不同（`shoulder_pan` 为 −z、`wrist_roll` 为 −x）。本项目的约定
（与仿真 `sim_so101`、硬件描述、技能层的收拢姿态一致）是零位"整条臂水平伸向正前方"、俯仰关节绕 +y。

换算是精确的：`q_官方 = s · q + o`，把 `Rot(a_i, o_i)` 并入下一个关节的原点、把 `s_i · a_i` 作为新转轴，
得到的链在任意关节角下与官方 URDF 的末端位姿逐点相同（`--check` 与测试验证；系数取 6 位小数，误差约 1 µm）。
基座系放在 `shoulder_pan` 转轴与安装底面的交点（官方 base_link 原点在转轴后方 3.88 cm）。
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np

from emb_core.geometry import Transform
from emb_core.kinematics import KinematicChain, RevoluteJoint
from emb_core.urdf import UrdfModel

URDF = ROOT / "assets" / "robots" / "so101" / "official" / "so101_new_calib.urdf"
OUT = ROOT / "configs" / "robot" / "chains" / "so101_arm.yaml"
# 官方 → 本项目：q_官方 = SIGNS · q + OFFSETS（弧度）。62.0° 来自上臂弯折：官方零位上臂方向与水平成 76.0°，
# 本项目零位为 14.0°（肘轴高于肩轴 2.8 cm，与仿真链相同），差 62.0°；肘关节反向补回使前臂保持水平。
SIGNS = (-1.0, 1.0, 1.0, 1.0, -1.0)
UPPER_ARM_DEG = math.degrees(math.atan2(0.1126, 0.028)) - math.degrees(math.atan2(0.028, 0.1126))
OFFSETS = (0.0, math.radians(UPPER_ARM_DEG), -math.radians(UPPER_ARM_DEG), 0.0, 0.0)


def _rot(axis: np.ndarray, angle: float) -> Transform:
    from emb_core.geometry import axis_angle_to_matrix

    return Transform(axis_angle_to_matrix(axis, angle), np.zeros(3))


def converted(official: KinematicChain) -> KinematicChain:
    """官方链 → 本项目约定的链（精确换算）。"""
    o0 = official.joints[0].origin
    base = Transform(np.eye(3), -np.array([o0.translation_m[0], o0.translation_m[1], 0.0]))
    joints, carry = [], base
    for j, s, off in zip(official.joints, SIGNS, OFFSETS, strict=True):
        joints.append(RevoluteJoint(j.name, carry @ j.origin, s * np.asarray(j.axis, float)))
        carry = _rot(np.asarray(j.axis, float), off)
    return KinematicChain("so101_arm", tuple(joints), carry @ official.tool, "base", "gripper_tcp")


def _rpy(R: np.ndarray) -> tuple[float, float, float]:
    """ZYX 外旋（与 KinematicChain.from_dict 的 rpy_rad 一致）。"""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    return math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0])


def to_yaml(chain: KinematicChain, sha: str) -> str:
    def f(v: float) -> str:
        r = round(float(v), 6)
        return "0.0" if r == 0 else repr(r)

    def vec(v: object) -> str:
        return "[" + ", ".join(f(x) for x in np.asarray(v, float)) + "]"

    lines = [
        "# SO-101 前 5 个关节（不含夹爪）的运动学链：由官方 URDF 精确换算到本项目约定（ADR-0029）。",
        "# 由 tools/so101_chain_from_urdf.py 生成，不要手工修改。",
        f"# 来源：assets/robots/so101/official/so101_new_calib.urdf（sha256 {sha[:16]}…，TheRobotStudio/SO-ARM100，Apache-2.0）",
        "# 约定：零位 = 整条臂水平伸向正前方（与仿真 sim_so101 相同）；q_官方 = s·q + o，",
        f"#   s = {list(SIGNS)}，o = {[round(math.degrees(v), 2) for v in OFFSETS]}°。",
        "# 与旧的近似链相比多了：肩俯仰轴前移 3.04 cm、手臂平面侧移 −1.83 cm（腕部回到中线）、TCP 下移 0.79 cm。",
        "# 注意：安全配置中 workspace 过滤器的维度等于关节数，SO-101 的 6 维（含夹爪）需要用本链前 5 维。",
        "name: so101_arm",
        "base_frame: base",
        "tip_frame: gripper_tcp",
        "joints:",
    ]
    for j in chain.joints:
        lines.append(
            f"  - {{name: {j.name}, xyz_m: {vec(j.origin.translation_m)}, "
            f"rpy_rad: {vec(_rpy(j.origin.rotation))}, axis: {vec(j.axis)}}}"
        )
    t = chain.tool
    lines.append(f"tool: {{xyz_m: {vec(t.translation_m)}, rpy_rad: {vec(_rpy(t.rotation))}}}")
    return "\n".join(lines) + "\n"


def max_error_m(
    a: KinematicChain,
    b: KinematicChain,
    n: int = 500,
    seed: int = 0,
    base: np.ndarray | None = None,
    mapping: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> float:
    rng = np.random.default_rng(seed)
    worst = 0.0
    for q in rng.uniform(-1.5, 1.5, (n, 5)):
        qa = q if mapping is None else np.asarray(mapping[0]) * q + np.asarray(mapping[1])
        pa = a.forward(qa).translation_m + (0 if base is None else base)
        worst = max(worst, float(np.linalg.norm(pa - b.forward(q).translation_m)))
    return worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    sha = hashlib.sha256(URDF.read_bytes()).hexdigest()
    official = UrdfModel.from_file(URDF).chain("base_link", "gripper_frame_link")
    new = converted(official)
    text = to_yaml(new, sha)
    written = KinematicChain.from_dict(__import__("yaml").safe_load(text))
    o0 = official.joints[0].origin.translation_m
    shift = np.array([o0[0], o0[1], 0.0])
    exact = max_error_m(official, written, base=-shift, mapping=(SIGNS, OFFSETS))
    if a.check:
        same = OUT.is_file() and OUT.read_text(encoding="utf-8") == text
        print(
            f"与官方 URDF 的最大末端误差 {exact * 1e3:.6f} mm；提交的链{'一致' if same else '已过期'}"
        )
        return 0 if same and exact < 1e-5 else 1  # 系数取 6 位小数，取整误差约 1 µm
    old = KinematicChain.from_yaml(OUT)
    diff = max_error_m(old, written)
    rng = np.random.default_rng(1)
    errs = [
        float(np.linalg.norm(old.forward(q).translation_m - written.forward(q).translation_m))
        for q in rng.uniform(-1.5, 1.5, (500, 5))
    ]
    OUT.write_text(text, encoding="utf-8")
    print(f"已写入 {OUT.relative_to(ROOT)}；与官方 URDF 的最大末端误差 {exact * 1e3:.6f} mm")
    print(
        f"旧链 vs 新链（同一关节角）：末端误差中位数 {np.median(errs) * 1e3:.1f} mm，最大 {diff * 1e3:.1f} mm"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
