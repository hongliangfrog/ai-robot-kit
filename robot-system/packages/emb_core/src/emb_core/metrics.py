"""指标（差距 G7 可观测性）：计数器 / 仪表 / 直方图，输出 Prometheus 文本格式。

零依赖、线程安全。服务端 `GET /metrics` 返回 `registry.render()`，可被 Prometheus / Grafana 直接抓取。

    from emb_core.metrics import REGISTRY
    REGISTRY.counter("tasks_total", "任务数", ["status"]).inc(status="succeeded")
    REGISTRY.histogram("skill_duration_seconds", "技能耗时", ["skill"]).observe(3.2, skill="pick_object")
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence

DEFAULT_BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300)


def _key(labels: Sequence[str], values: dict[str, str]) -> tuple[str, ...]:
    missing = [n for n in labels if n not in values]
    extra = [n for n in values if n not in labels]
    if missing or extra:
        raise ValueError(f"标签不匹配：缺 {missing}，多 {extra}")
    return tuple(str(values[n]) for n in labels)


def _escape(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_labels(names: Sequence[str], vals: Sequence[str], extra: str = "") -> str:
    parts = [n + '="' + _escape(v) + '"' for n, v in zip(names, vals, strict=True)]
    if extra:
        parts.append(extra)
    return "{" + ",".join(parts) + "}" if parts else ""


class _Metric:
    kind = ""

    def __init__(self, name: str, help_: str, labels: Sequence[str]) -> None:
        self.name, self.help, self.labels = name, help_, tuple(labels)
        self._lock = threading.Lock()


class Counter(_Metric):
    kind = "counter"

    def __init__(self, name: str, help_: str, labels: Sequence[str]) -> None:
        super().__init__(name, help_, labels)
        self._v: dict[tuple[str, ...], float] = {}

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        if amount < 0:
            raise ValueError("计数器只能增加")
        k = _key(self.labels, labels)
        with self._lock:
            self._v[k] = self._v.get(k, 0.0) + amount

    def value(self, **labels: str) -> float:
        with self._lock:
            return self._v.get(_key(self.labels, labels), 0.0)

    def render(self) -> list[str]:
        with self._lock:
            return [
                f"{self.name}{_fmt_labels(self.labels, k)} {v:g}"
                for k, v in sorted(self._v.items())
            ]


class Gauge(_Metric):
    kind = "gauge"

    def __init__(self, name: str, help_: str, labels: Sequence[str]) -> None:
        super().__init__(name, help_, labels)
        self._v: dict[tuple[str, ...], float] = {}

    def set(self, value: float, **labels: str) -> None:
        with self._lock:
            self._v[_key(self.labels, labels)] = float(value)

    def value(self, **labels: str) -> float:
        with self._lock:
            return self._v.get(_key(self.labels, labels), math.nan)

    def render(self) -> list[str]:
        with self._lock:
            return [
                f"{self.name}{_fmt_labels(self.labels, k)} {v:g}"
                for k, v in sorted(self._v.items())
            ]


class Histogram(_Metric):
    kind = "histogram"

    def __init__(
        self,
        name: str,
        help_: str,
        labels: Sequence[str],
        buckets: Sequence[float] = DEFAULT_BUCKETS,
    ) -> None:
        super().__init__(name, help_, labels)
        self.buckets = tuple(sorted(float(b) for b in buckets))
        self._v: dict[tuple[str, ...], tuple[list[int], float, int]] = {}

    def observe(self, value: float, **labels: str) -> None:
        k = _key(self.labels, labels)
        with self._lock:
            counts, s, n = self._v.get(k, ([0] * len(self.buckets), 0.0, 0))
            for i, b in enumerate(self.buckets):
                if value <= b:
                    counts[i] += 1
            self._v[k] = (counts, s + float(value), n + 1)

    def count(self, **labels: str) -> int:
        with self._lock:
            return self._v.get(_key(self.labels, labels), ([], 0.0, 0))[2]

    def render(self) -> list[str]:
        out = []
        with self._lock:
            for k, (counts, s, n) in sorted(self._v.items()):
                for b, c in zip(self.buckets, counts, strict=True):
                    le = 'le="' + format(b, "g") + '"'
                    out.append(f"{self.name}_bucket{_fmt_labels(self.labels, k, le)} {c}")
                inf = 'le="+Inf"'
                out.append(f"{self.name}_bucket{_fmt_labels(self.labels, k, inf)} {n}")
                out.append(f"{self.name}_sum{_fmt_labels(self.labels, k)} {s:g}")
                out.append(f"{self.name}_count{_fmt_labels(self.labels, k)} {n}")
        return out


class Registry:
    def __init__(self, prefix: str = "emb_") -> None:
        self.prefix = prefix
        self._m: dict[str, _Metric] = {}
        self._lock = threading.Lock()

    def _get(
        self, cls: type, name: str, help_: str, labels: Sequence[str], **kw: object
    ) -> _Metric:
        full = self.prefix + name
        with self._lock:
            m = self._m.get(full)
            if m is None:
                m = cls(full, help_, labels, **kw)
                self._m[full] = m
            elif not isinstance(m, cls) or m.labels != tuple(labels):
                raise ValueError(f"指标 {full} 已以不同类型 / 标签注册")
            return m

    def counter(self, name: str, help_: str = "", labels: Sequence[str] = ()) -> Counter:
        m = self._get(Counter, name, help_, labels)
        assert isinstance(m, Counter)
        return m

    def gauge(self, name: str, help_: str = "", labels: Sequence[str] = ()) -> Gauge:
        m = self._get(Gauge, name, help_, labels)
        assert isinstance(m, Gauge)
        return m

    def histogram(
        self,
        name: str,
        help_: str = "",
        labels: Sequence[str] = (),
        buckets: Sequence[float] = DEFAULT_BUCKETS,
    ) -> Histogram:
        m = self._get(Histogram, name, help_, labels, buckets=buckets)
        assert isinstance(m, Histogram)
        return m

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            metrics = sorted(self._m.values(), key=lambda m: m.name)
        for m in metrics:
            if m.help:
                lines.append(f"# HELP {m.name} {m.help}")
            lines.append(f"# TYPE {m.name} {m.kind}")
            lines += m.render()  # type: ignore[attr-defined]
        return "\n".join(lines) + "\n"


REGISTRY = Registry()
