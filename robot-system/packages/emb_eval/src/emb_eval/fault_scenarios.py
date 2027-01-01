"""场景级故障（集成待办第三轮 v3，路线图 S4）：在**装配好的整机**上注入，验证"停得住、说得清、能恢复"。

`FaultyDevice`（fault_injection.py）包的是单个设备方法；这里的故障作用在整机的数据通路上，
每种故障都可逆（`inject()` / `clear()`），便于在一次试验中注入 → 观察 → 恢复：

| 名字 | 注入点 | 期望系统行为 |
|---|---|---|
| `lidar_dropout` | `navigator.scan` 返回全 inf（激光电机停转 / 遮挡） | 碰撞监控 / SSM 按"无数据"保守处理；导航不应加速闯过去 |
| `lidar_error` | `navigator.scan` 抛 `HardwareError`（驱动报数据过期） | 碰撞监控停车（`collision_monitor:stale`）；任务失败给出设备类错误码 |
| `base_disconnect` | 底盘 `read_state` / `send_velocity` 抛 `HardwareError` | 导航立即中止；服务进入故障；错误码 E-DEV 类 |
| `pose_jump` | 定位器位姿突然偏移 `offset`（误匹配 / 被人搬动） | 融合定位的 EKF 拒绝或标记丢失；导航停车等待而不是按错误位姿走 |
| `supervisor_silent` | 心跳发送器不再转发（上层卡死的等效） | 监督方超时锁存 → 急停（仅 service / ros profile 有心跳线程） |

每个 `Scenario` 只依赖 `Assembly` 暴露的对象（agent / session / heartbeat），不依赖 MuJoCo，
单元测试用替身即可覆盖注入与恢复逻辑；整机演练见 `tools/fault_drill.py`。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.errors import HardwareError
from emb_core.types import Pose2D


@dataclass
class Scenario:
    name: str
    expect: str  # 期望行为（报告用）
    _undo: list[Callable[[], None]] = field(default_factory=list)
    active: bool = False

    def inject(self, asm: Any) -> None:  # pragma: no cover - 子类实现
        raise NotImplementedError

    def clear(self) -> None:
        while self._undo:
            self._undo.pop()()
        self.active = False


def _raw_base(asm: Any) -> Any:
    from emb_core.devices import unwrap

    return unwrap(asm.session.robot.base)


class LidarDropout(Scenario):
    def __init__(self, error: bool = False) -> None:
        super().__init__(
            "lidar_error" if error else "lidar_dropout",
            "碰撞监控停车并报设备错误" if error else "按无数据保守处理，不加速",
        )
        self.error = error

    def inject(self, asm: Any) -> None:
        nav = asm.agent.navigator
        orig = nav.scan
        if orig is None:
            raise ValueError("没有激光，无法注入激光故障")

        def scan() -> tuple[np.ndarray, np.ndarray]:
            if self.error:
                raise HardwareError("[注入] 激光数据过期")
            a, _r = orig()
            return a, np.full(np.shape(a), np.inf)

        nav.scan = scan
        self._undo.append(lambda: setattr(nav, "scan", orig))
        self.active = True


class BaseDisconnect(Scenario):
    def __init__(self) -> None:
        super().__init__("base_disconnect", "导航中止，服务进入故障，错误码 E-DEV")

    def inject(self, asm: Any) -> None:
        raw = _raw_base(asm)
        if callable(getattr(raw, "inject_fault", None)):
            # 带失效语义的底盘（MujocoBase / SerialBase / CanopenBase）：走驱动自己的故障锁存
            raw.inject_fault("[注入] 底盘断连")
            self._undo.append(lambda: raw.reset_fault())
        else:
            rs, sv = raw.read_state, raw.send_velocity

            def boom(*_a: Any, **_k: Any) -> Any:
                raise HardwareError("[注入] 底盘断连")

            raw.read_state, raw.send_velocity = boom, boom

            def undo() -> None:
                raw.read_state, raw.send_velocity = rs, sv

            self._undo.append(undo)
        self.active = True


class PoseJump(Scenario):
    def __init__(self, offset: Pose2D = Pose2D(0.5, 0.0, 0.3)) -> None:  # noqa: B008 - 冻结数据类，不可变
        super().__init__("pose_jump", "EKF 拒绝 / 标记丢失，导航停车等待")
        self.offset = offset

    def inject(self, asm: Any) -> None:
        loc = asm.agent.localizer
        if loc is None:
            raise ValueError("没有定位器，无法注入位姿跳变")
        target = getattr(loc, "inner", loc)  # 跳变发生在扫描匹配层，EKF 应该发现
        orig = target.pose2d
        off = self.offset

        def jumped() -> Pose2D:
            p: Pose2D = orig()
            return p.compose(off)

        target.pose2d = jumped
        self._undo.append(lambda: setattr(target, "pose2d", orig))
        self.active = True


class SupervisorSilent(Scenario):
    def __init__(self) -> None:
        super().__init__("supervisor_silent", "心跳超时 → 监督方锁存 → 急停")

    def inject(self, asm: Any) -> None:
        hb = getattr(asm, "heartbeat", None)
        if hb is None:
            raise ValueError("没有安全监督心跳（--no-supervisor 或未装配）")
        link = hb.link
        orig = link.heartbeat
        link.heartbeat = lambda seq: None
        self._undo.append(lambda: setattr(link, "heartbeat", orig))
        self.active = True


def all_scenarios() -> list[Scenario]:
    """顺序有意义：`supervisor_silent` 放最后（它会触发急停，后面的场景需要先复位）。"""
    return [
        LidarDropout(),
        LidarDropout(error=True),
        BaseDisconnect(),
        PoseJump(),
        SupervisorSilent(),
    ]
