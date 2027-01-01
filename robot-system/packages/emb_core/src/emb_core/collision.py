"""碰撞几何（差距 §2 运动规划）：胶囊体 / 有向包围盒 / 球的最近距离，机械臂连杆胶囊模型。

碰撞感知规划的基础：手臂每个连杆近似为一个胶囊体（线段 + 半径），环境（桌面、柜子、物体）近似为
轴对齐包围盒（AABB）或球，另一只手臂同样是胶囊体。`clearance(q)` 返回手臂到环境的最小距离，
小于安全余量即视为碰撞。全部是解析几何，纯 numpy，确定性，可单元测试。

坐标系：所有几何都在同一个坐标系（通常是机械臂基座系或世界系）中表达。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.geometry import Transform, axis_angle_to_matrix
from emb_core.kinematics import KinematicChain
from emb_core.types import FloatArray, VectorLike


@dataclass(frozen=True)
class Capsule:
    a: FloatArray
    b: FloatArray
    radius_m: float
    name: str = ""


@dataclass(frozen=True)
class Box:
    """轴对齐包围盒 [lo, hi]。"""

    lo: FloatArray
    hi: FloatArray
    name: str = ""

    @staticmethod
    def from_center(center: Sequence[float], half: Sequence[float], name: str = "") -> Box:
        c, h = np.asarray(center, float), np.abs(np.asarray(half, float))
        return Box(c - h, c + h, name)

    def contains(self, p: FloatArray, pad: float = 0.0) -> bool:
        return bool(np.all(p >= self.lo - pad) and np.all(p <= self.hi + pad))


@dataclass(frozen=True)
class Sphere:
    center: FloatArray
    radius_m: float
    name: str = ""


def point_segment_distance(p: FloatArray, a: FloatArray, b: FloatArray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom < 1e-18 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def segment_segment_distance(
    p1: FloatArray, q1: FloatArray, p2: FloatArray, q2: FloatArray
) -> float:
    """两条线段的最近距离（Ericson《Real-Time Collision Detection》§5.1.9）。"""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= eps:
            t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t, s = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def point_box_distance(p: FloatArray, box: Box) -> float:
    """点到 AABB 的有符号距离（在盒内为负）。"""
    d = np.maximum(box.lo - p, p - box.hi)
    outside = np.linalg.norm(np.maximum(d, 0.0))
    inside = min(float(np.max(d)), 0.0)
    return float(outside + inside)


def segment_box_distance(a: FloatArray, b: FloatArray, box: Box) -> float:
    """线段到 AABB 的距离（有符号）。在线段参数上做黄金分割搜索（距离函数沿线段是凸的）。"""

    def f(t: float) -> float:
        return point_box_distance(a + t * (b - a), box)

    lo, hi = 0.0, 1.0
    g = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in range(40):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2)
    return min(f1, f2, f(0.0), f(1.0))


def capsule_distance(c: Capsule, obj: Capsule | Box | Sphere) -> float:
    """胶囊体到另一个几何体的表面距离（负数 = 穿透）。"""
    if isinstance(obj, Capsule):
        return segment_segment_distance(c.a, c.b, obj.a, obj.b) - c.radius_m - obj.radius_m
    if isinstance(obj, Sphere):
        return point_segment_distance(obj.center, c.a, c.b) - c.radius_m - obj.radius_m
    return segment_box_distance(c.a, c.b, obj) - c.radius_m


@dataclass
class ArmCollisionModel:
    """机械臂的连杆胶囊模型：沿正运动学的关节原点连线生成胶囊（每段一个），末端加夹爪胶囊。

    `radii_m`：每段连杆的半径（长度 = 关节数；最后一段是夹爪）；`T_frame_base`：基座在规划坐标系中的位姿。
    """

    chain: KinematicChain
    radii_m: Sequence[float] = ()
    gripper_length_m: float = 0.06
    gripper_radius_m: float = 0.025
    T_frame_base: Transform = field(default_factory=Transform.identity)
    skip_first: int = 1  # 基座附近的短连杆不参与（与安装座必然接触）

    def joint_points(self, q: VectorLike) -> list[FloatArray]:
        """各关节原点 + TCP 在规划坐标系中的位置。"""
        qv = np.asarray(q, float)[: self.chain.num_joints]
        rot, trans = np.eye(3), np.zeros(3)
        pts = [trans.copy()]
        for j, ang in zip(self.chain.joints, qv, strict=True):
            trans = rot @ j.origin.translation_m + trans
            rot = rot @ j.origin.rotation
            rot = rot @ axis_angle_to_matrix(j.axis, float(ang))
            pts.append(trans.copy())
        tcp = rot @ self.chain.tool.translation_m + trans
        pts.append(tcp)
        R, t = np.asarray(self.T_frame_base.rotation), np.asarray(self.T_frame_base.translation_m)
        return [R @ p + t for p in pts]

    def capsules(self, q: VectorLike) -> list[Capsule]:
        pts = self.joint_points(q)
        n = len(pts) - 1
        radii = list(self.radii_m) or [0.03] * n
        caps = []
        for i in range(self.skip_first, n):
            a, b = pts[i], pts[i + 1]
            if float(np.linalg.norm(b - a)) < 1e-6:
                continue
            caps.append(Capsule(a, b, float(radii[min(i, len(radii) - 1)]), f"link{i}"))
        return caps


@dataclass
class CollisionWorld:
    """规划环境：静态障碍（台面、柜体）+ 可操作物体（抓取时排除目标物体）+ 其他手臂的胶囊。"""

    obstacles: list[Box | Sphere | Capsule] = field(default_factory=list)
    margin_m: float = 0.015

    def add_box(self, center: Sequence[float], half: Sequence[float], name: str = "") -> None:
        self.obstacles.append(Box.from_center(center, half, name))

    def add(self, items: Iterable[Box | Sphere | Capsule]) -> None:
        self.obstacles.extend(items)

    def clearance(self, caps: Sequence[Capsule], ignore: Iterable[str] = ()) -> float:
        """胶囊集合到环境的最小表面距离；`ignore` 里的名字不参与（例如正要抓的物体）。"""
        skip = set(ignore)
        best = math.inf
        for c in caps:
            for o in self.obstacles:
                if o.name and o.name in skip:
                    continue
                d = capsule_distance(c, o)
                best = min(best, d)
        return best

    def in_collision(self, caps: Sequence[Capsule], ignore: Iterable[str] = ()) -> bool:
        return self.clearance(caps, ignore) < self.margin_m
