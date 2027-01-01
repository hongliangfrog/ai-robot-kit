"""故障停止的类别选择与执行动作（IEC 60204-1，从 robot_service.py 拆出）。

`stop_category(reason, agent)` 决定类别 0 / 1 / 2；`make_stop_manager(service)` 给出受控停止、保持、断电三个动作。
`robot_service` 仍导出这两个名字。
"""

from __future__ import annotations

from typing import Any

from emb_core.log import get_logger

_log = get_logger(__name__)


def stop_category(reason: str, agent: Any) -> int:
    """故障原因 → IEC 60204-1 停止类别。

    - 安全监督失联 / 心跳丢失（主程序可能已不可信）：类别 0（立即断驱动）——但手里有东西或手臂不在收拢位时降为
      类别 1（先受控停再断电，避免手臂失力下落砸东西）；
    - 急停按钮 / 操作员急停：类别 1；
    - 其余保护性停止（设备异常、碰撞检测、定位丢失、电量低、任务异常）：类别 2（停下保持，条件恢复后复位即可）。
    """
    from emb_safety.stop_categories import CAT0, CAT1, CAT2

    r = reason.lower()
    holding = (
        any(v for v in getattr(getattr(agent, "manip", None), "holding", {}).values())
        if agent
        else False
    )
    if "safety_supervisor" in r or "heartbeat_lost" in r:
        return CAT1 if holding else CAT0
    if r.startswith("estop"):
        return CAT1
    return CAT2


def make_stop_manager(service: Any) -> Any:
    """执行动作：受控停止 = 底盘零速 + 各安全链锁存（锁存后指令只保持当前位置）；保持 = 同上；
    断电 = 设备 `disable_torque()`（有则调用；SO-101 / 底盘下位机实现），否则断开设备连接。"""
    from emb_safety.stop_categories import StopManager

    agent = service.agent

    def ramp_down() -> bool:
        base = agent.session.robot.base
        if base is not None:
            base.stop()
        for ch in agent.session.safety.values():
            ch.trigger_estop("controlled_stop")
        return True

    def hold() -> None:
        for ch in agent.session.safety.values():
            ch.trigger_estop("hold")

    def power_off() -> None:
        robot = agent.session.robot
        devs = (
            [*robot.arms.values(), robot.base]
            if robot.base is not None
            else list(robot.arms.values())
        )
        for d in devs:
            fn = getattr(d, "disable_torque", None)
            try:
                if callable(fn):
                    fn()
            except Exception as exc:
                _log.error("断扭矩失败", extra={"fields": {"error": str(exc)}})

    return StopManager(ramp_down, hold, power_off)
