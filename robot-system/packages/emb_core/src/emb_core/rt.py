"""实时周期执行（平台缺口 G4，Python 侧）：周期循环 + 抖动 / 超期统计 + 尽力而为的实时调度。

    loop = PeriodicLoop(period_s=0.01, fn=step, name="base-ctrl")
    rep = loop.configure_realtime(priority=80, cpu=3)    # 权限不足时降级，rep 里写明哪些没生效
    loop.run(max_cycles=1000)                            # 或 loop.start() 后台线程
    loop.stats.snapshot()                                # {"cycles", "overruns", "jitter_p99_us", ...}

Python 的 GIL / GC 决定了它只适合 ≤ 100 Hz 的外环；更高频的内环由 C++ `emb_runtime::RtLoop` 负责（同一套统计口径）。
- 绝对时间调度（下一周期 = 上次计划时刻 + 周期，不累积误差）；超期后跳过错过的周期（不追赶）；
- `configure_realtime`：`os.sched_setscheduler(SCHED_FIFO)`、`os.sched_setaffinity`、`gc.freeze()`；
  内存锁定（mlockall）需 ctypes 调 libc，失败只记录；非 Linux 平台全部降级。
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LoopStats:
    period_s: float
    window: int = 2000
    cycles: int = 0
    overruns: int = 0
    skipped: int = 0
    max_exec_s: float = 0.0
    _jitter: list[float] = field(default_factory=list)

    def record(self, jitter_s: float, exec_s: float) -> None:
        self.cycles += 1
        self.max_exec_s = max(self.max_exec_s, exec_s)
        if exec_s > self.period_s:
            self.overruns += 1
        self._jitter.append(abs(jitter_s))
        if len(self._jitter) > self.window:
            del self._jitter[: len(self._jitter) - self.window]

    def snapshot(self) -> dict[str, Any]:
        j = sorted(self._jitter)

        def pct(p: float) -> float:
            return j[min(len(j) - 1, int(p * len(j)))] * 1e6 if j else 0.0

        return {
            "cycles": self.cycles,
            "overruns": self.overruns,
            "skipped": self.skipped,
            "jitter_p50_us": round(pct(0.5), 1),
            "jitter_p99_us": round(pct(0.99), 1),
            "jitter_max_us": round(j[-1] * 1e6, 1) if j else 0.0,
            "max_exec_ms": round(self.max_exec_s * 1e3, 3),
        }


def configure_realtime(
    priority: int = 0, cpu: int | None = None, lock_memory: bool = False, freeze_gc: bool = True
) -> dict[str, str]:
    """尽力而为：返回每项设置的结果（ok / 原因）。不抛异常。"""
    rep: dict[str, str] = {}
    if priority > 0:
        try:
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(int(priority)))
            rep["sched_fifo"] = "ok"
        except (AttributeError, PermissionError, OSError) as exc:
            rep["sched_fifo"] = f"未生效：{exc}（需要 CAP_SYS_NICE 或 rtprio 限额）"
    if cpu is not None:
        try:
            os.sched_setaffinity(0, {int(cpu)})
            rep["affinity"] = "ok"
        except (AttributeError, OSError) as exc:
            rep["affinity"] = f"未生效：{exc}"
    if lock_memory:
        if sys.platform.startswith("linux"):
            try:
                import ctypes

                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                MCL_CURRENT, MCL_FUTURE = 1, 2
                rc = libc.mlockall(MCL_CURRENT | MCL_FUTURE)
                rep["mlockall"] = "ok" if rc == 0 else f"未生效：errno {ctypes.get_errno()}"
            except OSError as exc:
                rep["mlockall"] = f"未生效：{exc}"
        else:
            rep["mlockall"] = "未生效：非 Linux"
    if freeze_gc:
        gc.collect()
        if hasattr(gc, "freeze"):
            gc.freeze()
        rep["gc_freeze"] = "ok"
    return rep


class PeriodicLoop:
    def __init__(
        self,
        period_s: float,
        fn: Callable[[float], None],
        name: str = "rt-loop",
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if period_s <= 0:
            raise ValueError("period_s 必须为正")
        self.period_s = float(period_s)
        self.fn = fn
        self.name = name
        self.clock = clock
        self.sleep = sleep
        self.stats = LoopStats(self.period_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.rt_report: dict[str, str] = {}
        self._rt_cfg: dict[str, Any] | None = None

    def configure_realtime(self, **kw: Any) -> dict[str, str]:
        """在当前线程立即生效；若之后 `start()`，在后台线程里再应用一次（调度属性是按线程的）。"""
        self._rt_cfg = kw
        self.rt_report = configure_realtime(**kw)
        return self.rt_report

    def run(self, max_cycles: int | None = None) -> LoopStats:
        nxt = self.clock()
        n = 0
        while not self._stop.is_set() and (max_cycles is None or n < max_cycles):
            now = self.clock()
            jitter = now - nxt
            t0 = now
            self.fn(now)
            ex = self.clock() - t0
            self.stats.record(jitter, ex)
            n += 1
            nxt += self.period_s
            after = self.clock()
            if after > nxt:  # 超期：跳过已错过的周期，对齐到下一个未来时刻
                missed = int((after - nxt) / self.period_s) + 1
                self.stats.skipped += missed
                nxt += missed * self.period_s
            dt = nxt - self.clock()
            if dt > 0:
                self.sleep(dt)
        return self.stats

    def start(self) -> None:
        def body() -> None:
            if self._rt_cfg:
                self.rt_report = configure_realtime(**self._rt_cfg)
            self.run()

        self._stop.clear()
        self._thread = threading.Thread(target=body, name=self.name, daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
