"""协作式取消（差距 G11）：运行中的任务可以被安全取消，不留半截状态。

线程不能被强行打断（机器人手里可能拿着东西、底盘可能在动）。做法是**协作式**：
服务端 `token.cancel(reason)`，执行方在每个技能边界 `token.check()`（已取消时抛 `Cancelled`），
由执行方决定善后（停底盘、把手里的东西放回原处），再结束任务。

    token = CancelToken()
    ...工作线程...
    for step in plan:
        token.check()
        run(step)
"""

from __future__ import annotations

import threading


class Cancelled(Exception):
    """任务被取消（携带原因）。"""


class CancelToken:
    def __init__(self) -> None:
        self._ev = threading.Event()
        self.reason = ""

    def cancel(self, reason: str = "operator_cancel") -> None:
        self.reason = reason
        self._ev.set()

    @property
    def cancelled(self) -> bool:
        return self._ev.is_set()

    def check(self) -> None:
        if self._ev.is_set():
            raise Cancelled(self.reason)

    def wait(self, timeout_s: float) -> bool:
        """可被取消打断的等待；返回是否已取消。"""
        return self._ev.wait(timeout_s)


NEVER = CancelToken()  # 默认令牌：永远不会被取消（调用方未提供时使用）
