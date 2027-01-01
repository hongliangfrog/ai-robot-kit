"""URDF 解析（平台缺口 G1）：连杆 / 关节树 → 任意两连杆间的 `KinematicChain` + 关节限位。

    model = UrdfModel.from_file("robot.urdf")
    chain = model.chain("arm_base", "gripper_tcp")         # 中间的固定关节并入下一关节的 origin
    lo, hi = model.limits(chain.joint_names)
    T = model.fixed_transform("base_link", "head_camera")  # 两连杆间全为固定关节时的外参

安全：标准库 `xml.etree` 不防实体膨胀，解析前拒绝含 `<!DOCTYPE` / `<!ENTITY` 的文件；文件大小上限 8 MB。
支持关节类型：revolute / continuous（转动）、fixed；prismatic 抛 `ConfigError`（当前链只支持转动关节）。
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from emb_core.errors import ConfigError
from emb_core.geometry import Transform
from emb_core.kinematics import KinematicChain, RevoluteJoint

MAX_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    type: str
    parent: str
    child: str
    origin: Transform
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    lower: float = -math.pi
    upper: float = math.pi
    velocity: float = math.inf
    effort: float = math.inf


@dataclass
class UrdfModel:
    name: str
    links: list[str] = field(default_factory=list)
    joints: dict[str, UrdfJoint] = field(default_factory=dict)

    # ---------------------------------------------------------------- 解析

    @staticmethod
    def from_string(text: str) -> UrdfModel:
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise ConfigError("URDF 文件过大")
        head = text[:4096].upper()
        if "<!DOCTYPE" in head or "<!ENTITY" in text.upper():
            raise ConfigError("URDF 不允许包含 DOCTYPE / ENTITY（防实体膨胀攻击）")
        try:
            root = ET.fromstring(text)
        except ET.ParseError as exc:
            raise ConfigError(f"URDF 解析失败：{exc}") from exc
        if root.tag != "robot":
            raise ConfigError("URDF 根元素应为 <robot>")
        m = UrdfModel(root.get("name", "robot"))
        m.links = [str(ln.get("name")) for ln in root.findall("link")]
        for j in root.findall("joint"):
            name, typ = str(j.get("name")), str(j.get("type"))
            p, c = j.find("parent"), j.find("child")
            if p is None or c is None:
                raise ConfigError(f"关节 {name} 缺少 parent / child")
            o = j.find("origin")
            xyz = _floats(o.get("xyz") if o is not None else None, 3)
            rpy = _floats(o.get("rpy") if o is not None else None, 3)
            ax = j.find("axis")
            axis = tuple(_floats(ax.get("xyz") if ax is not None else "1 0 0", 3))
            lim = j.find("limit")
            lo, hi, vel, eff = -math.pi, math.pi, math.inf, math.inf
            if typ == "continuous":
                lo, hi = -1e9, 1e9
            if lim is not None:
                if typ == "revolute":
                    lo, hi = float(lim.get("lower", lo)), float(lim.get("upper", hi))
                vel = float(lim.get("velocity", vel))
                eff = float(lim.get("effort", eff))
            m.joints[name] = UrdfJoint(
                name,
                typ,
                str(p.get("link")),
                str(c.get("link")),
                Transform.from_xyz_rpy(xyz, rpy),
                axis,  # type: ignore[arg-type]
                lo,
                hi,
                vel,
                eff,
            )
        m._validate()
        return m

    @staticmethod
    def from_file(path: str | Path) -> UrdfModel:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"找不到 URDF：{p}")
        if p.stat().st_size > MAX_BYTES:
            raise ConfigError("URDF 文件过大")
        return UrdfModel.from_string(p.read_text(encoding="utf-8"))

    def _validate(self) -> None:
        children: dict[str, str] = {}
        links = set(self.links)
        for j in self.joints.values():
            if j.parent not in links or j.child not in links:
                raise ConfigError(f"关节 {j.name} 引用了不存在的连杆")
            if j.child in children:
                raise ConfigError(f"连杆 {j.child} 有多个父关节（URDF 必须是树）")
            children[j.child] = j.name
        roots = [ln for ln in self.links if ln not in children]
        if len(roots) != 1:
            raise ConfigError(f"URDF 应有且只有一个根连杆，实际 {roots}")

    # ---------------------------------------------------------------- 查询

    @property
    def root(self) -> str:
        kids = {j.child for j in self.joints.values()}
        return next(ln for ln in self.links if ln not in kids)

    def _parent_joint(self, link: str) -> UrdfJoint | None:
        for j in self.joints.values():
            if j.child == link:
                return j
        return None

    def path(self, base: str, tip: str) -> list[UrdfJoint]:
        """base → tip 的关节序列（tip 必须是 base 的后代）。"""
        out: list[UrdfJoint] = []
        cur = tip
        while cur != base:
            j = self._parent_joint(cur)
            if j is None:
                raise ConfigError(f"{tip} 不是 {base} 的后代")
            out.append(j)
            cur = j.parent
        return out[::-1]

    def chain(self, base: str, tip: str) -> KinematicChain:
        pending = Transform.identity()
        joints: list[RevoluteJoint] = []
        for j in self.path(base, tip):
            if j.type == "fixed":
                pending = pending @ j.origin
                continue
            if j.type not in ("revolute", "continuous"):
                raise ConfigError(f"关节 {j.name} 类型 {j.type} 暂不支持（只支持转动 / 固定）")
            joints.append(RevoluteJoint(j.name, pending @ j.origin, np.asarray(j.axis, float)))
            pending = Transform.identity()
        if not joints:
            raise ConfigError(f"{base} → {tip} 之间没有可动关节")
        return KinematicChain(f"{base}->{tip}", tuple(joints), pending, base, tip)

    def fixed_transform(self, base: str, tip: str) -> Transform:
        T = Transform.identity()
        for j in self.path(base, tip):
            if j.type != "fixed":
                raise ConfigError(f"{base} → {tip} 之间有可动关节 {j.name}")
            T = T @ j.origin
        return T

    def limits(self, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([self.joints[n].lower for n in names], float)
        hi = np.array([self.joints[n].upper for n in names], float)
        return lo, hi


def _floats(s: str | None, n: int) -> list[float]:
    if not s:
        return [0.0] * n
    v = [float(x) for x in s.split()]
    if len(v) != n:
        raise ConfigError(f"应为 {n} 个数：{s!r}")
    return v
