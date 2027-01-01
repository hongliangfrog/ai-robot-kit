"""设备包装层工具（迭代 v21）。

安全过滤（`SafeBase`）、安全监督（`SupervisedRobot`）、故障注入（`FaultyDevice`）都是包装层，
约定用 `.inner` 暴露被包装的对象。"拿到最里层的真实设备"只在这里实现一次。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

MAX_DEPTH = 16


def unwrap(obj: Any, until: Callable[[Any], bool] | None = None) -> Any:
    """沿 `.inner` 解包：`until` 为空时解到最里层；否则返回第一个满足 `until(x)` 的层（都不满足时返回最里层）。

    有环 / 过深（> 16 层）时停在当前层，不抛异常（诊断路径上不能因为工具函数出错而崩溃）。
    """
    cur = obj
    seen: set[int] = set()
    for _ in range(MAX_DEPTH):
        if until is not None and until(cur):
            return cur
        if id(cur) in seen:
            return cur
        seen.add(id(cur))
        nxt = _own_inner(cur)
        if nxt is None or nxt is cur:
            return cur
        cur = nxt
    return cur


def _own_inner(obj: Any) -> Any:
    """只取**本层自己**的内层对象，不经过 `__getattr__` 透传（否则会跳过一层）。

    - 类上定义了 `inner`（property，例如 `SafeBase` / `SupervisedRobot`）→ 调用它；
    - 实例字典里有 `inner` / `_inner`（`FusedLocalizer` 风格 / `FaultyDevice`）→ 取它。
    """
    if isinstance(getattr(type(obj), "inner", None), property):
        return obj.inner
    d = getattr(obj, "__dict__", None) or {}
    return d.get("inner", d.get("_inner"))
