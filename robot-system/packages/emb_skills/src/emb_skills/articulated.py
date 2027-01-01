"""可动部件操作（差距 §2 可动部件）：开抽屉（直线拉）、开门 / 柜门（绕铰链的圆弧拉）。

产业界通常把"开抽屉 / 开门"建模为**已知运动学约束下的末端轨迹**：
- 抽屉（prismatic）：把手沿抽屉轴线直线后拉；
- 门（revolute）：把手绕竖直铰链轴做圆弧运动，半径 = 把手到铰链的距离。

本模块生成笛卡尔路点（世界系），由 `ArmPlanner.cartesian` 逐段 IK 执行；执行中用本体感觉判断
"拉不动"（跟踪误差持续增大 → 卡住 / 锁着 → 停止并报告），而不是硬拉。

场景图中以 `Articulated` 记录部件：类型、把手位置、轴、当前开度、最大开度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from emb_core.errors import PlanningError
from emb_core.types import FloatArray


@dataclass
class Articulated:
    id: str
    kind: str  # drawer / door
    handle_m: FloatArray  # 关闭状态下把手位置（世界系）
    axis: FloatArray  # 抽屉：拉出方向（单位向量）；门：铰链轴（单位向量，通常竖直）
    hinge_m: FloatArray | None = None  # 门：铰链轴上一点
    max_open: float = 0.3  # 抽屉：米；门：弧度
    opening: float = 0.0  # 当前开度
    surface: str = ""  # 所属家具 / 台面
    names: tuple[str, ...] = ()
    place: str = ""  # 操作时去的地点（空 = 用所属台面的地点）

    def handle_at(self, opening: float) -> FloatArray:
        h = np.asarray(self.handle_m, float)
        if self.kind == "drawer":
            return h + np.asarray(self.axis, float) * opening
        if self.hinge_m is None:
            raise PlanningError(f"门 {self.id} 缺少铰链位置 hinge_m")
        k = np.asarray(self.axis, float)
        k = k / np.linalg.norm(k)
        r = h - np.asarray(self.hinge_m, float)
        # Rodrigues 旋转
        rr = (
            r * math.cos(opening)
            + np.cross(k, r) * math.sin(opening)
            + k * (k @ r) * (1 - math.cos(opening))
        )
        out: np.ndarray = np.asarray(self.hinge_m, float) + rr
        return out


@dataclass(frozen=True)
class OpenConfig:
    pre_grasp_m: float = 0.06  # 把手前方的接近距离
    step_m: float = 0.02  # 路点间距（沿弧长）
    stall_error_m: float = 0.015  # 跟踪误差超过此值且持续 → 判定卡住
    stall_steps: int = 5


def open_path(part: Articulated, target: float, cfg: OpenConfig | None = None) -> list[FloatArray]:
    """从当前开度到目标开度的把手路点（含起点）。"""
    c = cfg or OpenConfig()
    target = float(np.clip(target, 0.0, part.max_open))
    if part.kind == "drawer":
        length = abs(target - part.opening)
    elif part.kind == "door":
        if part.hinge_m is None:
            raise PlanningError(f"门 {part.id} 缺少铰链位置 hinge_m")
        radius = float(np.linalg.norm((np.asarray(part.handle_m) - np.asarray(part.hinge_m))[:2]))
        length = radius * abs(target - part.opening)
    else:
        raise PlanningError(f"不支持的可动部件类型 {part.kind!r}")
    n = max(1, int(math.ceil(length / c.step_m)))
    return [part.handle_at(part.opening + (target - part.opening) * k / n) for k in range(n + 1)]


def approach_points(
    part: Articulated, cfg: OpenConfig | None = None
) -> tuple[FloatArray, FloatArray]:
    """（接近点, 把手点）：接近方向与拉出方向相反（从外面伸向把手）。"""
    c = cfg or OpenConfig()
    h = part.handle_at(part.opening)
    if part.kind == "drawer":
        out = np.asarray(part.axis, float)
    else:
        # 门：接近方向 = 把手处圆弧的法向（远离铰链）
        r = h - np.asarray(part.hinge_m, float)
        r[2] = 0.0
        out = r / max(np.linalg.norm(r), 1e-9)
    return h + out * c.pre_grasp_m, h


class StallDetector:
    """拉不动检测：指令路点与实测末端的距离连续 N 步超过阈值 → 卡住。"""

    def __init__(self, cfg: OpenConfig | None = None) -> None:
        self.cfg = cfg or OpenConfig()
        self.count = 0

    def update(self, commanded: FloatArray, measured: FloatArray) -> bool:
        err = float(np.linalg.norm(np.asarray(commanded) - np.asarray(measured)))
        self.count = self.count + 1 if err > self.cfg.stall_error_m else 0
        return self.count >= self.cfg.stall_steps
