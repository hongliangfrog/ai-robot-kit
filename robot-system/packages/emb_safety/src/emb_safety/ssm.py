"""速度与分离监控（产业级清单 1.9，ISO/TS 15066 §5.5.4 / ISO 13855 公式）。

保护分离距离：
    S_p = S_h + S_r + S_s + C + Z_d + Z_r
    S_h = v_h · (T_r + T_s)                 人在机器人反应 + 停止期间走过的距离（v_h 默认 1.6 m/s）
    S_r = v_r · T_r                         机器人在反应时间内走过的距离
    S_s = v_r² / (2 a_stop)                 机器人制动距离（匀减速）
    C   = 侵入距离（手臂伸进检测区的余量）
    Z_d, Z_r = 人位置测量不确定度、机器人位置不确定度

给定当前分离距离 d，允许的最大机器人速度 v_r 满足 S_p(v_r) ≤ d：
    v_r²/(2a) + v_r·T_r + [v_h(T_r+T_s) + C + Z_d + Z_r − d] ≤ 0   → 解二次方程取正根。
T_s 与 v_r 有关（停止时间 = v_r / a），代入后 S_h = v_h(T_r + v_r/a)。

`allowed_speed(d, params)`：返回允许速度（≤ v_max）；`separation(v_r, params)`：给定速度需要的距离。
接到底盘安全过滤 / 手臂速度倍率（`SafetyChain.set_speed_scale(source="ssm")`）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SsmParams:
    v_human: float = 1.6  # m/s（ISO 13855 行走速度）
    t_react: float = 0.1  # 传感 + 计算 + 通信延迟（s）
    a_stop: float = 1.0  # 机器人制动减速度（m/s²，按实测填写）
    intrusion_c: float = 0.1  # m
    z_detect: float = 0.05  # 人位置测量不确定度（m）
    z_robot: float = 0.02  # 机器人定位不确定度（m）
    v_max: float = 0.3


def separation(v_r: float, p: SsmParams | None = None) -> float:
    c = p or SsmParams()
    t_s = v_r / c.a_stop
    return (
        c.v_human * (c.t_react + t_s)
        + v_r * c.t_react
        + v_r**2 / (2 * c.a_stop)
        + c.intrusion_c
        + c.z_detect
        + c.z_robot
    )


def allowed_speed(distance_m: float, p: SsmParams | None = None) -> float:
    """S_p(v) = v²/(2a) + v·(T_r + v_h/a) + [v_h·T_r + C + Z] ≤ d 的最大 v。"""
    c = p or SsmParams()
    A = 1.0 / (2 * c.a_stop)
    B = c.t_react + c.v_human / c.a_stop
    C0 = c.v_human * c.t_react + c.intrusion_c + c.z_detect + c.z_robot - distance_m
    if C0 >= 0:
        return 0.0
    disc = B * B - 4 * A * C0
    v = (-B + math.sqrt(disc)) / (2 * A)
    return max(0.0, min(c.v_max, v))


def speed_scale(distance_m: float, p: SsmParams | None = None) -> float:
    c = p or SsmParams()
    return allowed_speed(distance_m, c) / c.v_max
