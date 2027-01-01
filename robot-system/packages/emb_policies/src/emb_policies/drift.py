"""线上漂移监控（模型全链路 M10）：输入分布变了（换了场所、灯光、物体）模型就会悄悄变差。

- `Reference.from_samples(X)`：训练集每个特征的分位点分箱（10 箱）；
- `psi(ref, X_live)`：Population Stability Index，每个特征一个；> 0.1 注意、> 0.25 显著漂移；
- `ActionMonitor`：输出动作的异常：非有限值、超出训练集动作范围（按分位点扩 10%）、相邻动作块跳变过大；
- `DriftMonitor`：滑动窗口累积线上特征，每 `every` 个样本算一次 PSI，超阈值产生事件（进数据闭环触发器）。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Reference:
    edges: list[np.ndarray]
    frac: list[np.ndarray]
    names: tuple[str, ...] = ()

    @staticmethod
    def from_samples(X: np.ndarray, bins: int = 10, names: Sequence[str] = ()) -> Reference:
        X = np.asarray(X, float)
        edges, frac = [], []
        for j in range(X.shape[1]):
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, bins + 1)))
            if len(e) < 2:
                e = np.array([X[0, j] - 0.5, X[0, j] + 0.5])
            h, _ = np.histogram(np.clip(X[:, j], e[0], e[-1]), e)
            edges.append(e)
            frac.append(np.maximum(h / max(h.sum(), 1), 1e-4))
        return Reference(edges, frac, tuple(names))


def psi(ref: Reference, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    out = np.zeros(len(ref.edges))
    for j, (e, p) in enumerate(zip(ref.edges, ref.frac)):
        h, _ = np.histogram(np.clip(X[:, j], e[0], e[-1]), e)
        q = np.maximum(h / max(h.sum(), 1), 1e-4)
        out[j] = float(np.sum((q - p) * np.log(q / p)))
    return out


@dataclass
class ActionMonitor:
    lo: np.ndarray
    hi: np.ndarray
    max_jump: float = 0.3
    _last: np.ndarray | None = None
    counts: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def from_actions(A: np.ndarray, pad: float = 0.1, max_jump: float = 0.3) -> ActionMonitor:
        A = np.asarray(A, float)
        lo, hi = np.quantile(A, 0.001, axis=0), np.quantile(A, 0.999, axis=0)
        span = hi - lo
        return ActionMonitor(lo - pad * span, hi + pad * span, max_jump)

    def check(self, action: np.ndarray) -> list[str]:
        a = np.asarray(action, float).ravel()
        issues = []
        if not np.all(np.isfinite(a)):
            issues.append("non_finite")
        elif np.any(a < self.lo) or np.any(a > self.hi):
            issues.append("out_of_range")
        if (
            self._last is not None
            and np.all(np.isfinite(a))
            and float(np.max(np.abs(a - self._last))) > self.max_jump
        ):
            issues.append("jump")
        self._last = a
        for i in issues:
            self.counts[i] = self.counts.get(i, 0) + 1
        return issues


@dataclass
class DriftMonitor:
    ref: Reference
    window: int = 500
    every: int = 100
    warn: float = 0.1
    alarm: float = 0.25
    buf: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=500))
    n: int = 0

    def add(self, x: np.ndarray) -> dict[str, object] | None:
        self.buf.append(np.asarray(x, float).ravel())
        self.n += 1
        if self.n % self.every or len(self.buf) < min(self.window, self.every):
            return None
        p = psi(self.ref, np.stack(list(self.buf)))
        worst = int(np.argmax(p))
        level = "alarm" if p[worst] > self.alarm else "warn" if p[worst] > self.warn else "ok"
        if level == "ok":
            return None
        name = self.ref.names[worst] if worst < len(self.ref.names) else f"f{worst}"
        return {
            "kind": "input_drift",
            "level": level,
            "feature": name,
            "psi": round(float(p[worst]), 4),
            "features_over_warn": int((p > self.warn).sum()),
        }
