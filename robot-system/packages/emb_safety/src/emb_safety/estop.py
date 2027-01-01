"""软件急停（方案 6.4.5）：一键停止，锁存所有安全链。

- `SoftwareEStop.trigger(reason)`：锁存所有注册的机械臂安全链和底盘安全过滤；之后控制循环的每个周期都只下发保持指令，
  循环以 `safety_estop:software_estop` 结束。
- `KeyboardEStopListener`：后台线程读取终端，输入 `e`（或自定义键）+ 回车即触发。
  也可以接手柄等其他输入源：任何线程调用 `trigger()` 都可以。

**软件急停不能代替硬件急停**：硬件急停串在舵机电源上，断电，不依赖任何软件（real-robot-safety.md）。
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterable
from typing import Any, TextIO

from emb_core.log import get_logger
from emb_safety.base_filter import BaseSafetyFilter
from emb_safety.chain import SafetyChain

_log = get_logger(__name__)


class SoftwareEStop:
    """线程安全的软件急停。"""

    def __init__(
        self, chains: Iterable[SafetyChain] = (), base_filters: Iterable[BaseSafetyFilter] = ()
    ) -> None:
        self._chains = list(chains)
        self._bases = list(base_filters)
        self._lock = threading.Lock()
        self._triggered = threading.Event()
        self.reason = ""
        self._callbacks: list[Callable[[str], None]] = []

    @property
    def triggered(self) -> bool:
        return self._triggered.is_set()

    def on_trigger(self, callback: Callable[[str], None]) -> None:
        self._callbacks.append(callback)

    def trigger(self, reason: str = "software_estop") -> None:
        with self._lock:
            if self._triggered.is_set():
                return
            self.reason = reason
            for c in self._chains:
                c.trigger_estop(reason)
            for b in self._bases:
                b.trigger_estop(reason)
            self._triggered.set()
        _log.error("软件急停已触发", extra={"fields": {"reason": reason}})
        for cb in self._callbacks:
            try:
                cb(reason)
            except Exception:  # 急停路径上回调异常不能影响急停本身
                _log.exception("急停回调出错")

    def wait(self, timeout_s: float | None = None) -> bool:
        return self._triggered.wait(timeout_s)

    def reset(self) -> None:
        """操作员确认后解除软件急停（安全链 / 底盘过滤的锁存由调用方分别 reset）。"""
        with self._lock:
            if self._triggered.is_set():
                _log.warning("软件急停已解除", extra={"fields": {"reason": self.reason}})
            self._triggered.clear()
            self.reason = ""


class KeyboardEStopListener:
    """后台读取输入流，输入急停键即触发。"""

    def __init__(self, estop: SoftwareEStop, key: str = "e", stream: TextIO | None = None) -> None:
        self._estop = estop
        self._key = key.strip().lower()
        self._stream: Any = stream if stream is not None else sys.stdin
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="keyboard-estop", daemon=True)
        self._thread.start()
        _log.warning(f"软件急停已就绪：输入 {self._key!r} 回车立即停止")

    def _run(self) -> None:
        while not self._stop.is_set():
            line = self._stream.readline()
            if line == "":  # 输入流关闭
                return
            if line.strip().lower() == self._key:
                self._estop.trigger("software_estop")
                return

    def stop(self) -> None:
        # readline 阻塞无法强行打断；线程为 daemon，进程退出时自动结束
        self._stop.set()
