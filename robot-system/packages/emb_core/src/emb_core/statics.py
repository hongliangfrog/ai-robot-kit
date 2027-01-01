"""手臂静力矩（迭代 v52）：重力 + 末端负载 → 各关节静力矩，与舵机额定力矩比较。

    tau = Σ_links  J_com_iᵀ · (m_i g)  +  J_tcpᵀ · (m_payload g)

用于：
- 选型 / 硬件评审：额定负载（`arms.payload_kg`）在最不利姿态下是否超过舵机力矩（`joints[].effort`）；
- 运行时：抓取前按物体估计质量判断能否举起（`too_heavy` 的依据，比经验阈值更可靠）。

雅可比用数值差分（每个关节 1e-6 rad），链只有 5 ~ 7 个关节，开销可忽略。
"""

from __future__ import annotations

from typing import Any

import numpy as np

G = np.array([0.0, 0.0, -9.81])


def _point_jacobian(chain: Any, q: np.ndarray, point_in_tip: np.ndarray, upto: int) -> np.ndarray:
    """前 `upto` 个关节对"第 upto 个关节后连杆上的某点"的位置雅可比（3 × n，数值差分）。"""
    from emb_core.kinematics import KinematicChain

    sub = KinematicChain("sub", chain.joints[:upto], _tool(point_in_tip))
    n = len(q)
    J = np.zeros((3, n))
    base = sub.forward(q[:upto]).translation_m
    eps = 1e-6
    for i in range(upto):
        dq = q[:upto].copy()
        dq[i] += eps
        J[:, i] = (sub.forward(dq).translation_m - base) / eps
    return J


def _tool(p: np.ndarray) -> Any:
    from emb_core.geometry import Transform

    return Transform.from_xyz_rpy(p, (0.0, 0.0, 0.0))


def gravity_torques(spec: Any, side: str, q: Any, payload_kg: float = 0.0) -> np.ndarray:
    """给定关节角，各关节静力矩（N·m）。关节顺序同 `spec.arm_joints`。"""
    chain = spec.arm_chain(side, from_chassis=True)
    qv = np.asarray(q, float)
    tau = np.zeros(len(qv))
    for i, j in enumerate(spec.arm_joints):
        ls = spec.arm_links.get(j.name)
        if ls is None:
            continue
        J = _point_jacobian(chain, qv, np.asarray(ls.com, float), i + 1)
        tau += J.T @ (ls.mass_kg * G)
    if payload_kg > 0:
        J = _point_jacobian(chain, qv, np.asarray(spec.raw["arms"]["tcp"], float), len(qv))
        tau += J.T @ (payload_kg * G)
    return -tau  # 执行器需要提供的力矩（与重力矩相反）


def worst_case(
    spec: Any, side: str = "left", payload_kg: float | None = None, n: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """关节空间采样找各关节最大静力矩，与额定力矩比较。返回 {关节: {max_nm, rated_nm, ratio}}。"""
    rng = np.random.default_rng(seed)
    lo = np.array([j.lower for j in spec.arm_joints])
    hi = np.array([j.upper for j in spec.arm_joints])
    pk = float(spec.raw["arms"].get("payload_kg", 0.0)) if payload_kg is None else float(payload_kg)
    worst = np.zeros(len(lo))
    for _ in range(n):
        worst = np.maximum(worst, np.abs(gravity_torques(spec, side, rng.uniform(lo, hi), pk)))
    out = {}
    for j, w in zip(spec.arm_joints, worst, strict=True):
        out[j.name] = {
            "max_nm": round(float(w), 4),
            "rated_nm": j.effort,
            "ratio": round(float(w) / j.effort, 3),
        }
    return {"payload_kg": pk, "joints": out, "ok": all(v["ratio"] <= 1.0 for v in out.values())}


def max_payload(spec: Any, side: str, q: Any, margin: float = 0.8) -> float:
    """给定姿态下，各关节力矩不超过 `margin` × 额定时，末端能承受的最大负载（kg）。"""
    t0 = np.abs(gravity_torques(spec, side, q, 0.0))
    t1 = np.abs(gravity_torques(spec, side, q, 1.0)) - t0  # 每 kg 负载的额外力矩
    cap = np.array([j.effort * margin for j in spec.arm_joints]) - t0
    with np.errstate(divide="ignore", invalid="ignore"):
        per = np.where(t1 > 1e-9, cap / t1, np.inf)
    return float(max(0.0, np.min(per)))
