"""单一参数化硬件描述（迭代 v41）：`configs/hardware/<name>.yaml` → `HardwareSpec`。

URDF / MJCF / Blender / BOM / 质量报告的生成器都只读这个对象（`emb_core.hw_gen`、`tools/hw_gen.py`、
`tools/blender/build_robot.py`），不再各自硬编码尺寸。

    spec = HardwareSpec.load(Path("configs/hardware/wheeled_humanoid.yaml"))
    chain = spec.arm_chain("left")          # 底盘系 → 左臂 TCP 的 KinematicChain（与 URDF / MJCF 一致）
    spec.arm_mount("right")                  # 右臂基座在底盘系的位置
    spec.arm_sides                           # 臂名：双臂 ("left", "right")；单臂按 arms.mounts（ADR-0029）
    spec.total_mass_kg

坐标：底盘中心地面投影为原点，x 前 y 左 z 上（REP-103）。单位：米、千克、弧度。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.errors import ConfigError

ARM_SIDES = (
    "left",
    "right",
)  # 双臂（未写 arms.mounts 时）的臂名；单臂等其他构型见 HardwareSpec.arm_sides
SUPPORTED_SCHEMA = 1


@dataclass(frozen=True)
class ArmJointSpec:
    name: str
    origin: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float
    upper: float
    velocity: float
    effort: float


@dataclass(frozen=True)
class LinkShape:
    shape: str  # cylinder | capsule | box
    mass_kg: float
    radius_m: float = 0.0
    length_m: float = 0.0
    frm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    to: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def inertia_diag(self) -> tuple[float, float, float]:
        """主惯量（在形状自身坐标系，均质近似；胶囊按等长圆柱近似，误差 < 10%）。"""
        m = self.mass_kg
        if self.shape == "box":
            x, y, z = self.size_m
            return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)
        if self.shape == "cylinder":
            r, h = self.radius_m, self.length_m
            ixx = m * (3 * r * r + h * h) / 12
            return (ixx, ixx, m * r * r / 2)
        r = self.radius_m  # capsule：沿 from→to 方向为长轴
        h = float(np.linalg.norm(np.subtract(self.to, self.frm)))
        ixx = m * (3 * r * r + h * h) / 12
        return (m * r * r / 2, ixx, ixx)  # 长轴近似取 x（SO-101 的连杆沿 x 延伸）

    @property
    def com(self) -> tuple[float, float, float]:
        if self.shape == "capsule":
            return tuple(float(v) for v in (np.add(self.frm, self.to) / 2))  # type: ignore[return-value]
        if self.shape == "box":
            return self.center
        return (0.0, 0.0, self.length_m / 2)


def _vec(v: Any, n: int, what: str) -> tuple[float, ...]:
    try:
        out = tuple(float(x) for x in v)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{what} 应为 {n} 个数：{v!r}") from exc
    if len(out) != n:
        raise ConfigError(f"{what} 应为 {n} 个数：{v!r}")
    return out


def _pos(d: Mapping[str, Any], key: str, what: str) -> float:
    v = d.get(key)
    if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
        raise ConfigError(f"{what}.{key} 应为正数：{v!r}")
    return float(v)


@dataclass
class HardwareSpec:
    raw: dict[str, Any]
    name: str
    revision: str
    arm_joints: tuple[ArmJointSpec, ...]
    arm_links: dict[str, LinkShape] = field(default_factory=dict)
    source: str = ""

    # ---------------------------------------------------------------- 加载与校验

    @staticmethod
    def from_dict(d: Mapping[str, Any], source: str = "") -> HardwareSpec:
        d = dict(d)
        ver = d.get("schema_version", SUPPORTED_SCHEMA)
        if ver != SUPPORTED_SCHEMA:
            raise ConfigError(f"硬件描述 schema_version = {ver}，当前只支持 {SUPPORTED_SCHEMA}")
        for sec in ("base", "torso", "head", "arms", "limits"):
            if not isinstance(d.get(sec), Mapping):
                raise ConfigError(f"硬件描述缺少 {sec} 段")
        base, arms = d["base"], d["arms"]
        for k in ("radius_m", "height_m", "mass_kg"):
            _pos(base, k, "base")
        if base.get("kind") not in ("omni3", "diff"):
            raise ConfigError(f"base.kind 只能是 omni3 / diff：{base.get('kind')!r}")
        joints = []
        for j in arms.get("joints") or []:
            lo, hi = _vec(j.get("limit"), 2, f"arms.joints.{j.get('name')}.limit")
            if not lo < hi:
                raise ConfigError(f"arms.joints.{j.get('name')}.limit 应 lower < upper")
            axis = _vec(j.get("axis"), 3, f"arms.joints.{j.get('name')}.axis")
            if float(np.linalg.norm(axis)) < 1e-9:
                raise ConfigError(f"arms.joints.{j.get('name')}.axis 长度为零")
            joints.append(
                ArmJointSpec(
                    str(j["name"]),
                    _vec(j.get("origin"), 3, "origin"),  # type: ignore[arg-type]
                    axis,  # type: ignore[arg-type]
                    lo,
                    hi,
                    _pos(j, "velocity", "joint"),
                    _pos(j, "effort", "joint"),
                )
            )
        if len(joints) < 1:
            raise ConfigError("arms.joints 至少一个关节")
        names = [j.name for j in joints]
        if len(set(names)) != len(names):
            raise ConfigError(f"arms.joints 关节名重复：{names}")
        links: dict[str, LinkShape] = {}
        for n, ls in dict(arms.get("links") or {}).items():
            if n not in names:
                raise ConfigError(f"arms.links.{n} 不对应任何关节")
            shape = str(ls.get("shape"))
            if shape not in ("cylinder", "capsule", "box"):
                raise ConfigError(f"arms.links.{n}.shape 不支持：{shape}")
            links[n] = LinkShape(
                shape,
                _pos(ls, "mass_kg", f"arms.links.{n}"),
                float(ls.get("radius_m", 0.0)),
                float(ls.get("length_m", 0.0)),
                _vec(ls.get("from", [0, 0, 0]), 3, "from"),  # type: ignore[arg-type]
                _vec(ls.get("to", [0, 0, 0]), 3, "to"),  # type: ignore[arg-type]
                _vec(ls.get("size_m", [0, 0, 0]), 3, "size_m"),  # type: ignore[arg-type]
                _vec(ls.get("center", [0, 0, 0]), 3, "center"),  # type: ignore[arg-type]
            )
        stow = arms.get("stow_rad")
        if stow is not None:
            s = _vec(stow, len(joints), "arms.stow_rad")
            for j, v in zip(joints, s, strict=True):
                if not j.lower <= v <= j.upper:
                    raise ConfigError(
                        f"arms.stow_rad：{j.name} = {v} 超出限位 [{j.lower}, {j.upper}]"
                    )
        spec = HardwareSpec(
            d,
            str(d.get("name", "robot")),
            str(d.get("revision", "?")),
            tuple(joints),
            links,
            source,
        )
        spec._check_envelope()
        return spec

    @staticmethod
    def load(path: str | Path) -> HardwareSpec:
        from emb_core.config import load_yaml

        p = Path(path)
        return HardwareSpec.from_dict(load_yaml(p), str(p))

    def _check_envelope(self) -> None:
        """臂基座必须在底盘外廓内（ADR-0020：手臂收拢时不伸出底盘，导航膨胀半径才成立）。"""
        a = self.raw["arms"]
        for side in self.arm_sides:
            mx, my, _ = self.arm_mount(side)
            r = math.hypot(mx, my) + float(a["base"]["radius_m"])
            if r > float(self.raw["base"]["radius_m"]) + 1e-9:
                raise ConfigError(
                    f"{side} 臂基座外缘到中心 {r:.3f} m 超出底盘外廓 {self.raw['base']['radius_m']} m"
                )

    # ---------------------------------------------------------------- 派生量

    @property
    def base_kind(self) -> str:
        return str(self.raw["base"]["kind"])

    @property
    def arm_joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.arm_joints)

    @property
    def arm_sides(self) -> tuple[str, ...]:
        """臂名（也是 URDF / MJCF 的连杆前缀与外参帧名）。

        `arms.mounts`（ADR-0029）给出时按其键，例如单臂 `{arm: [0.10, -0.16, 0.84]}`；
        否则为双臂 `("left", "right")`，安装位姿由 `mount_x_m` / `mount_y_m`（左 +y、右 −y）/ `mount_z_m` 给出。
        """
        mounts = self.raw["arms"].get("mounts")
        return tuple(str(k) for k in mounts) if mounts else ARM_SIDES

    def arm_mount(self, side: str) -> tuple[float, float, float]:
        """臂基座（`<side>_base` 连杆原点）在底盘系的位置。"""
        if side not in self.arm_sides:
            raise ConfigError(f"臂只能是 {self.arm_sides}：{side}")
        a = self.raw["arms"]
        mounts = a.get("mounts")
        if mounts:
            x, y, z = _vec(mounts[side], 3, f"arms.mounts.{side}")
            return (x, y, z)
        y = float(a["mount_y_m"]) * (1 if side == "left" else -1)
        return (float(a["mount_x_m"]), y, float(a["mount_z_m"]))

    def arm_chain(self, side: str, from_chassis: bool = False) -> Any:
        """臂的 `KinematicChain`：默认从臂基座（`<side>_base`）到 TCP；`from_chassis=True` 时从底盘原点起算。"""
        from emb_core.geometry import Transform
        from emb_core.kinematics import KinematicChain, RevoluteJoint

        joints = []
        for i, j in enumerate(self.arm_joints):
            origin = Transform.from_xyz_rpy(j.origin, (0.0, 0.0, 0.0))
            if i == 0 and from_chassis:
                origin = Transform.from_xyz_rpy(self.arm_mount(side), (0.0, 0.0, 0.0)) @ origin
            joints.append(RevoluteJoint(f"{side}_{j.name}", origin, np.asarray(j.axis, float)))
        tool = Transform.from_xyz_rpy(_vec(self.raw["arms"]["tcp"], 3, "arms.tcp"), (0.0, 0.0, 0.0))
        base = "chassis" if from_chassis else f"{side}_base"
        return KinematicChain(f"{side}_arm", tuple(joints), tool, base, f"{side}_tcp")

    def arm_reach_m(self) -> float:
        """臂的最大伸展（各段长度之和 + TCP，从肩关节起算；粗略上界，用于可达性提示）。"""
        segs = [float(np.linalg.norm(j.origin)) for j in self.arm_joints[1:]]
        return float(sum(segs) + np.linalg.norm(_vec(self.raw["arms"]["tcp"], 3, "tcp")))

    @property
    def total_mass_kg(self) -> float:
        b, t, h, a = self.raw["base"], self.raw["torso"], self.raw["head"], self.raw["arms"]
        wheels = 3 if self.base_kind == "omni3" else 2
        m = (
            float(b["mass_kg"])
            + wheels * float(b["wheel"]["mass_kg"])
            + float(b.get("bumper", {}).get("mass_kg", 0))
        )
        m += float(t["mass_kg"]) + float(h["neck"]["mass_kg"]) + float(h["shell"]["mass_kg"])
        per_arm = float(a["base"]["mass_kg"]) + sum(ls.mass_kg for ls in self.arm_links.values())
        return m + len(self.arm_sides) * per_arm

    @property
    def top_z_m(self) -> float:
        """整机最高点（头顶）。"""
        t, h = self.raw["torso"], self.raw["head"]
        return (
            float(t["mount_z_m"])
            + float(h["mount"][2])
            + float(h["shell"]["z_m"])
            + float(h["shell"]["radius_m"])
        )

    def head_camera_pose(self) -> tuple[tuple[float, float, float], float]:
        """头部相机在底盘系的位置与下俯角（rad）。"""
        t, h = self.raw["torso"], self.raw["head"]
        mx, my, mz = (float(v) for v in h["mount"])
        cx, cy, cz = (float(v) for v in h["camera"]["pos"])
        return (mx + cx, my + cy, float(t["mount_z_m"]) + mz + cz), math.radians(
            float(h["camera"]["pitch_down_deg"])
        )

    def base_model(self) -> Any:
        """底盘运动学模型（迭代 v55，`emb_core.base_kinematics`）：轮径 / 轮距 / 轮角都来自这份描述。

        omni3：轮角取 `wheel.angles_deg`（与 URDF / Blender 同一数值）；diff：轮距 = 2 × `wheel.center_radius_m`。
        CANopen 底盘驱动用它把机体速度换算成轮速，里程计用它反算。
        """
        from emb_core.base_kinematics import DiffDrive, Omni

        w = self.raw["base"]["wheel"]
        if self.base_kind == "omni3":
            return Omni(
                float(w["radius_m"]),
                float(w["center_radius_m"]),
                tuple(math.radians(float(a)) for a in w["angles_deg"]),
            )
        return DiffDrive(float(w["radius_m"]), 2 * float(w["center_radius_m"]))

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "revision": self.revision,
            "base_kind": self.base_kind,
            "total_mass_kg": round(self.total_mass_kg, 3),
            "top_z_m": round(self.top_z_m, 3),
            "arm_dof": len(self.arm_joints),
            "arms": list(self.arm_sides),
            "arm_reach_m": round(self.arm_reach_m(), 3),
        }


def default_spec_path(config_root: Path, name: str = "wheeled_humanoid") -> Path:
    return Path(config_root) / "hardware" / f"{name}.yaml"


def check_safety_config(spec: HardwareSpec, safety: Mapping[str, Any]) -> list[str]:
    """安全配置（configs/safety/*.json）不得宽于硬件（迭代 v56）：限位在硬件限位以内、速度不超过额定。

    关节顺序：臂关节（`spec.arm_joints`）+ 夹爪（若安全配置多一维）。
    """
    out: list[str] = []
    jl = dict(safety.get("joint_limits") or {})
    lo, hi = list(jl.get("lower_rad") or []), list(jl.get("upper_rad") or [])
    vmax = list(dict(safety.get("velocity_limits") or {}).get("max_rad_s") or [])
    names = [j.name for j in spec.arm_joints]
    hw_lo = [j.lower for j in spec.arm_joints]
    hw_hi = [j.upper for j in spec.arm_joints]
    hw_v = [j.velocity for j in spec.arm_joints]
    g = spec.raw["arms"].get("gripper")
    if g and len(lo) > len(names):
        names.append(str(g.get("joint", "gripper")))
        hw_lo.append(float(g["limit"][0]))
        hw_hi.append(float(g["limit"][1]))
        hw_v.append(math.inf)

    def given(v: list[Any], i: int) -> bool:  # null = 未标定（加载安全链时另有报错），这里跳过
        return i < len(v) and v[i] is not None

    for i, n in enumerate(names):
        if given(lo, i) and float(lo[i]) < hw_lo[i] - 1e-9:
            out.append(f"{n}：安全下限 {lo[i]} 低于硬件下限 {hw_lo[i]}")
        if given(hi, i) and float(hi[i]) > hw_hi[i] + 1e-9:
            out.append(f"{n}：安全上限 {hi[i]} 高于硬件上限 {hw_hi[i]}")
        if given(vmax, i) and float(vmax[i]) > hw_v[i] + 1e-9:
            out.append(f"{n}：安全速度 {vmax[i]} 超过硬件额定 {hw_v[i]}")
    return out


def check_against_limits(spec: HardwareSpec, nav_follower: Mapping[str, Any]) -> list[str]:
    """导航配置的限速不应超过硬件限值（迭代 v41）。返回问题列表。"""
    lim = spec.raw["limits"]
    out = []
    v = nav_follower.get("max_linear_m_s")
    if v is not None and float(v) > float(lim["base_max_linear_m_s"]):
        out.append(f"follower.max_linear_m_s = {v} 超过硬件限值 {lim['base_max_linear_m_s']}")
    w = nav_follower.get("max_angular_rad_s")
    if w is not None and float(w) > float(lim["base_max_angular_rad_s"]):
        out.append(f"follower.max_angular_rad_s = {w} 超过硬件限值 {lim['base_max_angular_rad_s']}")
    return out
