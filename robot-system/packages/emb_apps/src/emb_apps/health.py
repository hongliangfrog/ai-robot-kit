"""服务的周期健康检查（从 robot_service.py 拆出）：设备可读、机械臂遥测、定位、电量。

每个检查返回 `HealthIssue` 列表；critical 使 `RobotService` 进入 FAULT。`robot_service` 仍导出这两个名字。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class HealthIssue:
    severity: str  # "warning" | "critical"
    source: str
    message: str


class HealthMonitor:
    """周期性检查设备与系统状态。每个检查返回问题列表；critical 使服务进入 FAULT。"""

    def __init__(self, agent: Any, min_loc_score: float = 0.4, low_soc: float = 0.1) -> None:
        self.agent = agent
        self.min_loc_score = float(min_loc_score)
        self.low_soc = float(low_soc)
        self.checks: list[Callable[[], list[HealthIssue]]] = [
            self._devices,
            self._arms_telemetry,
            self._localization,
            self._battery,
        ]

    def _devices(self) -> list[HealthIssue]:
        out = []
        robot = self.agent.session.robot
        for name, cam in robot.cameras.items():
            try:
                cam.read()
            except Exception as exc:
                out.append(
                    HealthIssue("critical", f"camera:{name}", f"{type(exc).__name__}: {exc}")
                )
        lidar = getattr(robot, "lidar", None) or getattr(
            getattr(self.agent, "platform", None), "lidar", None
        )
        if lidar is not None:
            try:
                lidar.read()
            except Exception as exc:
                out.append(HealthIssue("critical", "lidar", f"{type(exc).__name__}: {exc}"))
        if robot.base is not None:
            try:
                robot.base.read_state()
            except Exception as exc:
                out.append(HealthIssue("critical", "base", f"{type(exc).__name__}: {exc}"))
        for name, arm in robot.arms.items():
            try:
                arm.read_state()
            except Exception as exc:
                out.append(HealthIssue("critical", f"arm:{name}", f"{type(exc).__name__}: {exc}"))
        return out

    def _arms_telemetry(self) -> list[HealthIssue]:
        out = []
        for name, arm in self.agent.session.robot.arms.items():
            fn = getattr(arm, "check_telemetry", None)
            if callable(fn):
                try:
                    for msg in fn():
                        out.append(HealthIssue("critical", f"arm:{name}", msg))
                except Exception as exc:
                    out.append(HealthIssue("warning", f"arm:{name}", f"遥测读取失败：{exc}"))
        return out

    def _localization(self) -> list[HealthIssue]:
        loc = self.agent.localizer
        if loc is None:
            return []
        # G2：融合定位（EKF）判定丢失 → critical（停车、等待重定位），不能带着错误位姿继续导航
        if getattr(loc, "lost", False):
            return [
                HealthIssue(
                    "critical",
                    "localization",
                    f"定位丢失（置信度 {float(getattr(loc, 'confidence', 0.0)):.2f}，需要重定位）",
                )
            ]
        s = float(loc.last_score)
        if s and s < self.min_loc_score:
            return [
                HealthIssue(
                    "warning",
                    "localization",
                    f"扫描匹配得分 {s:.2f} < {self.min_loc_score}（可能跟丢，需要重定位）",
                )
            ]
        return []

    def _battery(self) -> list[HealthIssue]:
        b = self.agent.battery
        if b is None:
            return []
        soc = float(b.soc())
        if soc < self.low_soc and not b.charging:
            return [HealthIssue("critical", "battery", f"电量 {soc:.0%} 过低")]
        return []

    def run(self) -> list[HealthIssue]:
        issues: list[HealthIssue] = []
        for c in self.checks:
            try:
                issues += c()
            except Exception as exc:  # 检查本身出错也是问题
                issues.append(HealthIssue("warning", c.__name__, f"检查失败：{exc}"))
        return issues
