"""轮式人形智能体的每回合生命周期（从 humanoid.py 拆出）：仿真复位、真机开机重定位、遥测挂载、任务判定。

`humanoid` 仍导出这些名字，旧的导入路径不变。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from emb_core.errors import ConfigError
from emb_core.types import Pose2D

if TYPE_CHECKING:
    from emb_apps.humanoid import HumanoidAgent

# 收拢姿态（与 humanoid.STOW_RAD 是同一个值；humanoid 从这里导入）
STOW_RAD = np.array([0.0, -1.75, 1.55, 1.75, 0.0, 1.0])


def reset_world(
    session: Any,
    start: Pose2D,
    seed: int | None = None,
    object_xy: Mapping[str, Sequence[float]] | None = None,
) -> None:
    """（仅仿真）复位场景（keyframe + 可选域随机化），把底盘放到起点，可选把物体移到指定水平位置。"""
    scene = session.extras.get("scene")
    if scene is None:
        raise ConfigError("reset_world 只能用于仿真；真机用 start_on_robot()（重定位 + 清空状态）")
    scene.reset(seed)
    for arm in session.robot.arms.values():
        arm.set_position(STOW_RAD)
    base = session.robot.base
    base.reset_pose(start)
    for name, xy in dict(object_xy or {}).items():
        T = scene.object_pose(name)
        T[0, 3], T[1, 3] = float(xy[0]), float(xy[1])
        scene.set_object_pose(name, T)
    for chain in session.safety.values():
        chain.reset()
    if session.base_safety is not None:
        session.base_safety.reset()
    # 仿真底盘的故障锁存（第三轮 v2 / 故障演练）：每次试验从无故障开始
    from emb_core.devices import unwrap

    raw = unwrap(base)
    if getattr(raw, "fault", "") and callable(getattr(raw, "reset_fault", None)):
        raw.reset_fault()


def attach_telemetry(agent: HumanoidAgent, path: str | Path) -> Any:
    """给智能体挂上遥测（JSONL 事件流）；导航每个周期记录定位估计，仿真中附带真值用于算定位误差。"""
    from emb_data.telemetry import TelemetryWriter

    tw = TelemetryWriter(path, agent.session.clock.now_s)
    agent.telemetry = tw
    from emb_core.devices import unwrap

    raw = unwrap(agent.session.robot.base)
    has_truth = hasattr(raw, "true_pose")

    def on_tick(pose: Pose2D, _now: float) -> None:
        extra: dict[str, Any] = {}
        if has_truth:
            tp = raw.true_pose()
            extra = {"true_x": round(tp.x_m, 4), "true_y": round(tp.y_m, 4)}
        if agent.localizer is not None:
            extra["score"] = round(float(agent.localizer.last_score), 3)
        tw.pose(pose.x_m, pose.y_m, pose.yaw_rad, **extra)

    agent.navigator.on_tick = on_tick
    agent.session.extras.setdefault("closers", []).append(tw.close)
    return tw


def reset_agent(
    agent: HumanoidAgent,
    start: Pose2D,
    seed: int | None = None,
    object_xy: Mapping[str, Sequence[float]] | None = None,
    soc: float = 1.0,
) -> None:
    """复位场景 + 智能体内部状态（语义地图、抓持、定位、电量、行人），每次试验从零开始。"""
    reset_world(agent.session, start, seed, object_xy)
    _clear_agent_state(agent)
    if agent.localizer is not None:
        agent.localizer.set_pose(start)
    if agent.battery is not None and hasattr(agent.battery, "set_soc"):
        agent.battery.set_soc(soc)
    for p in agent.pedestrians.values():
        p.park()


def _clear_agent_state(agent: HumanoidAgent) -> None:
    for o in list(agent.object_map.query()):
        agent.object_map.forget(o.label)
    agent.manip.holding = {k: None for k in agent.manip.holding}
    agent.log.clear()


def start_on_robot(agent: HumanoidAgent, initial: Pose2D | None = None) -> bool:
    """真机开机：清空智能体状态 → 用初始位姿（上次停机位置 / 充电桩 / 操作员给定）做激光重定位。

    返回重定位是否成功；失败时不允许开始任务（调用方应提示操作员把机器人推到已知地点或手动给定位姿）。
    """
    _clear_agent_state(agent)
    if agent.localizer is None:
        return True
    candidates = list(agent.places.values())
    if initial is not None:
        agent.localizer.set_pose(initial)
        candidates.insert(0, initial)
    return bool(agent.localizer.relocalize(candidates))


def task_success(session: Any, obj: str, target: str, radius_m: float = 0.05) -> bool:
    """判定（仿真真值）：obj 水平方向在 target 中心 radius 内，且高于 target 底部、静止。"""
    scene = session.extras["scene"]
    p = scene.object_pose(obj)[:3, 3]
    t = scene.object_pose(target)[:3, 3]
    return bool(np.linalg.norm(p[:2] - t[:2]) < radius_m and p[2] > t[2] - 0.03)
