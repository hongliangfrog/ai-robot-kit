"""迭代 v21：设备包装层解包。"""

from __future__ import annotations

import unittest
from typing import Any


class _Prop:
    def __init__(self, inner: Any) -> None:
        self._x = inner

    @property
    def inner(self) -> Any:
        return self._x


class _Faulty:
    """模拟 FaultyDevice：`_inner` + `__getattr__` 透传（不能被当成跳过一层）。"""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _Raw:
    name = "raw"


class UnwrapTest(unittest.TestCase):
    def test_unwrap_all_layers(self) -> None:
        from emb_core.devices import unwrap

        raw = _Raw()
        self.assertIs(unwrap(_Prop(_Faulty(_Prop(raw)))), raw)
        self.assertIs(unwrap(raw), raw)

    def test_faulty_does_not_skip_layer(self) -> None:
        from emb_core.devices import unwrap

        mid = _Prop(_Raw())
        f = _Faulty(mid)
        self.assertIs(unwrap(f, until=lambda x: x is mid), mid)

    def test_until_first_match(self) -> None:
        from emb_core.devices import unwrap

        raw = _Raw()
        outer = _Prop(_Prop(raw))
        self.assertIs(unwrap(outer, until=lambda x: isinstance(x, _Raw)), raw)
        self.assertIs(unwrap(outer, until=lambda x: True), outer)

    def test_cycle_safe(self) -> None:
        from emb_core.devices import unwrap

        a = _Faulty(None)
        a._inner = a
        self.assertIs(unwrap(a), a)


if __name__ == "__main__":
    unittest.main()
