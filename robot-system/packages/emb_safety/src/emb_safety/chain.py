"""安全链：按顺序执行过滤器，ESTOP 锁存。

规则（与 C++ `SafetyChain` 一致）：
1. 已锁存：直接返回保持指令，level=ESTOP，reasons=("latched",)。
2. 依次执行过滤器，每个过滤器接收上一个的输出；level 取最大值，reasons 按顺序累积。
3. 任一过滤器返回 ESTOP：停止后续过滤，输出保持指令并锁存。
4. 锁存只能通过 `reset()` 解除（需要人工确认后调用）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from emb_core.errors import SafetyViolation
from emb_core.interfaces import SafetyDecision, SafetyFilter, SafetyLevel
from emb_core.log import get_logger
from emb_core.types import JointCommand, JointState
from emb_safety.filters import hold_command

_log = get_logger(__name__)


@dataclass
class SafetyStats:
    """运行统计，写入评测报告（方案 8.0.9 监控指标）。"""

    calls: int = 0
    clamped: int = 0
    estops: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def record(self, decision: SafetyDecision) -> None:
        self.calls += 1
        if decision.level is SafetyLevel.CLAMPED:
            self.clamped += 1
        elif decision.level is SafetyLevel.ESTOP:
            self.estops += 1
        for r in decision.reasons:
            key = r.split(":")[0]
            self.reasons[key] = self.reasons.get(key, 0) + 1


class SafetyChain:
    """有状态的安全链（锁存 ESTOP）。"""

    def __init__(self, filters: Sequence[SafetyFilter], name: str = "safety") -> None:
        self.name = name
        self.filters: tuple[SafetyFilter, ...] = tuple(filters)
        self._latched = False
        self._latch_reasons: tuple[str, ...] = ()
        self.stats = SafetyStats()

    @property
    def latched(self) -> bool:
        return self._latched

    @property
    def latch_reasons(self) -> tuple[str, ...]:
        return self._latch_reasons

    @property
    def speed_scale(self) -> float:
        """当前运行时降速倍率（1 = 按配置上限）。"""
        return min((float(getattr(f, "runtime_scale", 1.0)) for f in self.filters), default=1.0)

    def set_speed_scale(self, scale: float, source: str = "runtime") -> None:
        """运行时降速（只能收紧，(0, 1]）。

        多个来源（灰度策略 `canary`、手臂工作区有人 `arm_zone`、操作员 `runtime`）各自设置自己的倍率，
        生效的是**所有来源的最小值**：一个来源恢复到 1.0 不会把另一个来源的降速取消。
        """
        import math

        from emb_core.errors import ValidationError

        s = float(scale)
        if not math.isfinite(s):
            raise ValidationError(f"降速倍率无效：{scale!r}")
        sources: dict[str, float] = self.__dict__.setdefault("_scale_sources", {})
        sources[str(source)] = min(1.0, max(1e-3, s))
        eff = min(sources.values())
        for f in self.filters:
            fn = getattr(f, "set_runtime_scale", None)
            if callable(fn):
                fn(eff)

    def reset(self) -> None:
        """解除锁存。只应在人工确认现场安全后调用。"""
        if self._latched:
            _log.warning("安全锁存被解除", extra={"fields": {"reasons": self._latch_reasons}})
        self._latched = False
        self._latch_reasons = ()

    def trigger_estop(self, reason: str = "software_estop") -> None:
        """外部急停（软件急停、其他安全链、看门狗）：立即锁存，下一次 filter 起只输出保持指令。

        线程安全：只写一个布尔和一个元组（Python 中赋值是原子的）。
        """
        self._latch_reasons = (reason,)
        self._latched = True

    def filter(self, cmd: JointCommand, state: JointState) -> SafetyDecision:
        if self._latched:
            decision = SafetyDecision(
                SafetyLevel.ESTOP, hold_command(state, cmd.stamp_s), ("latched",)
            )
            self.stats.record(decision)
            return decision
        level = SafetyLevel.OK
        reasons: list[str] = []
        current = cmd
        for f in self.filters:
            d = f.filter(current, state)
            level = max(level, d.level)
            reasons.extend(d.reasons)
            current = d.command
            if d.level is SafetyLevel.ESTOP:
                self._latched = True
                self._latch_reasons = tuple(reasons)
                _log.error("安全急停", extra={"fields": {"reasons": reasons}})
                current = hold_command(state, cmd.stamp_s)
                break
        decision = SafetyDecision(level, current, tuple(reasons))
        self.stats.record(decision)
        return decision

    def filter_strict(self, cmd: JointCommand, state: JointState) -> JointCommand:
        """严格模式：任何非 OK 判定都抛 `SafetyViolation`。用于离线校验，不用于控制循环。"""
        d = self.filter(cmd, state)
        if d.level is not SafetyLevel.OK:
            raise SafetyViolation(f"安全链拒绝：{d.level.name} {d.reasons}")
        return d.command


class PassThroughFilter:
    """不做任何检查的过滤器，只用于测试和纯仿真调试。真机配置禁止使用。"""

    name = "pass_through"

    def filter(self, cmd: JointCommand, state: JointState) -> SafetyDecision:
        return SafetyDecision(SafetyLevel.OK, cmd)
