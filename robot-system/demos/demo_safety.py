#!/usr/bin/env python3
"""安全链演示：逐条展示每种情况下的判定（对应 docs/guides/real-robot-safety.md）。"""

from __future__ import annotations

import _path  # noqa: F401

from emb_core.types import BaseVelocity, JointCommand, JointState
from emb_safety import BaseSafetyFilter, SoftwareEStop, build_chain

CFG = {
    "schema_version": 1,
    "speed_scale": 0.5,
    "joint_limits": {"lower_rad": [-1.0, -1.0], "upper_rad": [1.0, 1.0], "margin_rad": 0.05},
    "velocity_limits": {"max_rad_s": [2.0, 2.0]},
    "workspace": {
        "chain": {
            "name": "planar2",
            "joints": [
                {"name": "a", "xyz_m": [0, 0, 0], "axis": [0, 0, 1]},
                {"name": "b", "xyz_m": [0.3, 0, 0], "axis": [0, 0, 1]},
            ],
            "tool": {"xyz_m": [0.2, 0, 0]},
        },
        "min_xyz_m": [-0.1, -0.6, -0.1],
        "max_xyz_m": [0.6, 0.6, 0.1],
    },
    "effort_limits": {"max_abs_nm": [2.0, 2.0], "require_effort": True},
}


def show(tag: str, d) -> None:  # type: ignore[no-untyped-def]
    pos = ", ".join(f"{v:+.3f}" for v in d.command.position_rad)
    print(f"{tag:<34} {d.level.name:<8} hold={d.command.hold!s:<5} → [{pos}]  {list(d.reasons)}")


def main() -> int:
    chain = build_chain(CFG, control_period_s=1 / 30)
    q = JointState(("a", "b"), [0.0, 0.0], effort_nm=[0.1, 0.1])
    print("控制周期 1/30 s，speed_scale 0.5 → 每周期最大 2.0 × 0.5 / 30 = 0.033 rad\n")
    show("正常小步", chain.filter(JointCommand(position_rad=[0.02, -0.02]), q))
    show("超速（大步）→ 限幅", chain.filter(JointCommand(position_rad=[0.5, 0.0]), q))
    near = JointState(("a", "b"), [0.94, 0.0], effort_nm=[0.1, 0.1])
    show("超出关节限位 → 裁剪", chain.filter(JointCommand(position_rad=[1.2, 0.0]), near))
    back = JointState(("a", "b"), [2.9, 0.0], effort_nm=[0.1, 0.1])
    chain2 = build_chain(
        {**CFG, "joint_limits": {"lower_rad": [-3.2, -3.2], "upper_rad": [3.2, 3.2]}}, 1 / 30
    )
    show("末端出工作空间 → 急停", chain2.filter(JointCommand(position_rad=[2.93, 0.0]), back))
    show("锁存后的任何指令", chain2.filter(JointCommand(position_rad=[0.0, 0.0]), q))
    chain3 = build_chain(CFG, 1 / 30)
    show(
        "力矩超限 → 急停",
        chain3.filter(
            JointCommand(position_rad=[0.0, 0.0]),
            JointState(("a", "b"), [0, 0], effort_nm=[0.1, 3.0]),
        ),
    )
    chain4 = build_chain(CFG, 1 / 30)
    show(
        "没有力矩数据（require_effort）",
        chain4.filter(JointCommand(position_rad=[0.0, 0.0]), JointState(("a", "b"), [0, 0])),
    )

    print("\n软件急停：")
    chain5 = build_chain(CFG, 1 / 30)
    base = BaseSafetyFilter(max_linear_m_s=0.3)
    estop = SoftwareEStop([chain5], [base])
    estop.trigger()
    show("  机械臂", chain5.filter(JointCommand(position_rad=[0.01, 0.0]), q))
    d = base.filter(BaseVelocity(vx_m_s=0.2, stamp_s=0.0))
    print(
        f"  底盘                             {d.level.name:<8} v=({d.command.vx_m_s}, {d.command.wz_rad_s})  {list(d.reasons)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
