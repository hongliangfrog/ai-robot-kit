"""力控技能（平台缺口 G6）：接触检测、守护移动、恒力擦拭、螺旋搜孔插入。

与硬件解耦：力读数、末端位置指令都用回调注入（`emb_hal.ft_sensor` 的 `read().force_n`、
`ManipulationSkills` 的笛卡尔小步移动），便于仿真 / 真机 / 测试共用。

    ok, info = guarded_move(move_to, read_force, start, direction, max_dist=0.1, f_stop=5.0)
    wipe(move_to, read_force, path_xy, z0, f_target=8.0)
    peg_in_hole(move_to, read_force, hole_xy, z_top, depth=0.02)

- `ContactDetector`：力模长的 CUSUM 式检测（滑动基线 + 阈值 + 持续帧数），抗单帧噪声；
- 守护移动：沿方向小步前进，接触即停，返回接触点；
- 恒力擦拭：沿路径移动，法向（z）用导纳（`impedance.AdmittanceController` 的一维 PI 形式）维持目标压力；
- 搜孔：阿基米德螺旋搜索，竖直力突然下降（落进孔口）→ 导纳插入，侧向力大 → 按侧向力方向顺从修正；
  超过深度 / 力上限 / 步数 → 失败并抬起。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.types import VectorLike

MoveTo = Callable[[np.ndarray], bool]  # 末端目标位置（世界 / 基座系，调用方约定）→ 是否执行成功
ReadForce = Callable[[], np.ndarray]  # → 外力 (3,)（N，与位置同一坐标系）


@dataclass
class ContactDetector:
    threshold_n: float = 4.0
    hold_frames: int = 3
    baseline_alpha: float = 0.02
    baseline: float | None = None
    _count: int = 0

    def update(self, f: VectorLike) -> bool:
        m = float(np.linalg.norm(np.asarray(f, float)[:3]))
        if self.baseline is None:
            self.baseline = m
        excess = m - self.baseline
        if excess > self.threshold_n:
            self._count += 1
        else:
            self._count = 0
            self.baseline += self.baseline_alpha * (m - self.baseline)  # 只在未接触时更新基线
        return self._count >= self.hold_frames

    def reset(self) -> None:
        self.baseline, self._count = None, 0


def guarded_move(
    move_to: MoveTo,
    read_force: ReadForce,
    start: Sequence[float],
    direction: Sequence[float],
    max_dist: float = 0.1,
    step: float = 0.002,
    f_stop: float = 5.0,
    detector: ContactDetector | None = None,
) -> tuple[bool, dict[str, object]]:
    d = np.asarray(direction, float)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    p = np.asarray(start, float).copy()
    det = detector or ContactDetector(threshold_n=f_stop)
    det.reset()
    det.update(read_force())
    n = int(math.ceil(max_dist / step))
    for k in range(n):
        p = p + d * step
        if not move_to(p):
            return False, {"reason": "move_failed", "position": p, "travel": (k + 1) * step}
        if det.update(read_force()):
            return True, {"reason": "contact", "position": p, "travel": (k + 1) * step}
    return False, {"reason": "no_contact", "position": p, "travel": max_dist}


def wipe(
    move_to: MoveTo,
    read_force: ReadForce,
    path_xy: Sequence[Sequence[float]],
    z0: float,
    f_target: float = 8.0,
    kp: float = 2e-4,
    ki: float = 5e-4,
    dt: float = 0.02,
    step: float = 0.005,
    z_limit: float = 0.02,
    f_max: float = 25.0,
) -> tuple[bool, dict[str, object]]:
    """恒力擦拭：力沿 −z 为正压力（f_z 读数为 +）。z 相对 z0 的修正限幅 ±`z_limit`。"""
    P = np.asarray(path_xy, float)
    z, integ = z0, 0.0
    errs: list[float] = []
    for a, b in zip(P[:-1], P[1:]):
        L = float(np.linalg.norm(b - a))
        for t in np.linspace(0.0, 1.0, max(2, int(math.ceil(L / step)) + 1))[1:]:
            xy = a + (b - a) * t
            fz = float(read_force()[2])
            if fz > f_max:
                return False, {"reason": "overforce", "fz": fz}
            e = f_target - fz
            integ = max(-0.05, min(0.05, integ + e * dt))
            z = max(z0 - z_limit, min(z0 + z_limit, z - (kp * e + ki * integ)))
            if not move_to(np.array([xy[0], xy[1], z])):
                return False, {"reason": "move_failed"}
            errs.append(e)
    rms = float(np.sqrt(np.mean(np.square(errs)))) if errs else 0.0
    return True, {"reason": "done", "force_rms_err": rms, "samples": len(errs)}


def z_top_travel(z_top: float, depth: float, surface_z: float = 0.0) -> float:
    """守护下压的最大行程：从起点到表面 + 插入深度（孔位准确时一次下压即插到位）。
    `surface_z` 是表面的名义高度（调用方坐标系，默认 0）。"""
    return max(0.005, float(z_top) - float(surface_z)) + float(depth)


def peg_in_hole(
    move_to: MoveTo,
    read_force: ReadForce,
    hole_xy: Sequence[float],
    z_top: float,
    depth: float = 0.02,
    f_contact: float = 5.0,
    pitch: float = 0.001,
    max_radius: float = 0.006,
    step_z: float = 0.0005,
    k_lat: float = 2e-5,
    f_max: float = 30.0,
    max_steps: int = 3000,
) -> tuple[bool, dict[str, object]]:
    """1) 下压到接触（守护移动）；2) 螺旋搜索：保持轻压，竖直力明显下降 → 找到孔口；3) 插入：
    侧向力按顺从方向修正 xy，竖直小步下压到 `depth`。"""
    cx, cy = float(hole_xy[0]), float(hole_xy[1])
    ok, info = guarded_move(
        move_to,
        read_force,
        (cx, cy, z_top),
        (0, 0, -1),
        max_dist=z_top_travel(z_top, depth),
        f_stop=f_contact,
    )
    if not ok:
        if info["reason"] == "no_contact":
            # 孔位估计已经足够准：下压全程没碰到表面 = 直接进孔（下压距离覆盖了插入深度）
            p = np.asarray(info["position"], float)
            return True, {
                "reason": "inserted_direct",
                "depth": float(info["travel"]),  # type: ignore[arg-type]
                "xy": (float(p[0]), float(p[1])),
                "steps": 0,
            }
        return False, {"reason": f"approach_{info['reason']}"}
    z_c = float(np.asarray(info["position"])[2])
    x, y = cx, cy
    th, steps, found = 0.0, 0, False
    f_ref = float(read_force()[2])
    while steps < max_steps:
        r = pitch * th / (2 * math.pi)
        if r > max_radius:
            break
        x, y = cx + r * math.cos(th), cy + r * math.sin(th)
        if not move_to(np.array([x, y, z_c])):
            return False, {"reason": "move_failed"}
        fz = float(read_force()[2])
        if fz < 0.4 * f_ref:  # 压力突然消失：落进孔口
            found = True
            break
        th += max(0.2, 0.002 / max(r, 1e-4))  # 弧长约 2 mm 一步
        steps += 1
    if not found:
        move_to(np.array([x, y, z_top]))
        return False, {"reason": "hole_not_found", "steps": steps}
    z = z_c
    while z > z_c - depth and steps < max_steps:
        f = np.asarray(read_force(), float)
        if float(np.linalg.norm(f)) > f_max:
            move_to(np.array([x, y, z_top]))
            return False, {"reason": "jammed", "depth": z_c - z}
        x -= k_lat * f[0]  # 侧向顺从：沿受力方向让开
        y -= k_lat * f[1]
        z -= step_z
        if not move_to(np.array([x, y, z])):
            return False, {"reason": "move_failed"}
        steps += 1
    ok = z <= z_c - depth + 1e-9
    return ok, {
        "reason": "inserted" if ok else "timeout",
        "depth": z_c - z,
        "xy": (x, y),
        "steps": steps,
    }
