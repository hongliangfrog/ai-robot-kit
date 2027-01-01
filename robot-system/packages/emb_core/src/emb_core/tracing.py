"""追踪（差距 G7 可观测性）：每个任务一棵 span 树（任务 → 计划步骤 → 技能 → 子动作），可导出 JSON。

失败复盘时最常问的是"时间花在哪了、哪一步开始出错"。日志是平的，span 树是有结构的：

    with tracer.span("task", instruction="把杯子放到柜台上") as t:
        with tracer.span("navigate_to", target="table"):
            ...
        with tracer.span("pick_object", object_id="obj_3") as s:
            s.set(arm="left")
            s.fail("grasp_missed")

- 线程本地的当前 span 栈（服务的工作线程各自独立）；
- 结束的根 span 进入最近 N 条的环形缓冲，`recent()` 查询，`to_dict()` 导出（可写进飞行记录）；
- 字段兼容 OpenTelemetry 的 span 模型（name / start / end / attributes / status / children），
  以后可直接转 OTLP 导出到 Jaeger / Tempo。
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    start_s: float
    attributes: dict[str, Any] = field(default_factory=dict)
    end_s: float | None = None
    status: str = "ok"  # ok / error
    error: str = ""
    children: list[Span] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return (self.end_s if self.end_s is not None else time.monotonic()) - self.start_s

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    def fail(self, error: str) -> None:
        self.status, self.error = "error", str(error)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "duration_s": round(self.duration_s, 4),
            "status": self.status,
            "error": self.error,
            "attributes": {
                k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                for k, v in self.attributes.items()
            },
            "children": [c.to_dict() for c in self.children],
        }

    def walk(self) -> Iterator[Span]:
        yield self
        for c in self.children:
            yield from c.walk()

    def first_error(self) -> Span | None:
        """深度优先找第一个出错的叶子（"哪一步开始出错"）。"""
        for c in self.children:
            e = c.first_error()
            if e is not None:
                return e
        return self if self.status == "error" else None


class Tracer:
    def __init__(self, keep: int = 100) -> None:
        self._local = threading.local()
        self._done: deque[Span] = deque(maxlen=keep)
        self._lock = threading.Lock()

    def _stack(self) -> list[Span]:
        st = getattr(self._local, "stack", None)
        if st is None:
            st = self._local.stack = []
        return st

    @property
    def current(self) -> Span | None:
        st = self._stack()
        return st[-1] if st else None

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        st = self._stack()
        parent = st[-1] if st else None
        s = Span(
            name,
            parent.trace_id if parent else uuid.uuid4().hex[:16],
            uuid.uuid4().hex[:8],
            time.monotonic(),
            dict(attrs),
        )
        if parent is not None:
            parent.children.append(s)
        st.append(s)
        try:
            yield s
        except BaseException as exc:
            s.fail(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            s.end_s = time.monotonic()
            st.pop()
            if parent is None:
                with self._lock:
                    self._done.append(s)

    def recent(self, n: int = 20) -> list[Span]:
        with self._lock:
            return list(self._done)[-n:]


TRACER = Tracer()
