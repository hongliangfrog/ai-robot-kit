"""迭代 v10 / v14：力传感器过载锁存与复位。"""

from __future__ import annotations

import unittest


class FtOverloadTest(unittest.TestCase):
    def _ft(self):  # type: ignore[no-untyped-def]
        from emb_hal.ft_sensor import SimFtSensor

        st = {"f": [0.0] * 6}
        ft = SimFtSensor(contact=lambda: st["f"], overload_n=50.0, filter_tau_s=0.0)
        ft.connect()
        return ft, st

    def test_overload_latches(self) -> None:
        ft, st = self._ft()
        st["f"] = [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]
        ft.read()
        self.assertTrue(ft.overloaded)
        st["f"] = [0.0] * 6
        ft.read()
        self.assertTrue(ft.overloaded)  # 卸载后仍锁存，直到人工复位

    def test_reset_refused_while_loaded(self) -> None:
        ft, st = self._ft()
        st["f"] = [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]
        ft.read()
        self.assertFalse(ft.reset_overload())
        self.assertTrue(ft.overloaded)

    def test_reset_after_unload(self) -> None:
        ft, st = self._ft()
        st["f"] = [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]
        ft.read()
        st["f"] = [0.0] * 6
        self.assertTrue(ft.reset_overload())
        self.assertFalse(ft.overloaded)

    def test_reset_requires_connect(self) -> None:
        from emb_core.errors import DeviceNotConnectedError
        from emb_hal.ft_sensor import SimFtSensor

        with self.assertRaises(DeviceNotConnectedError):
            SimFtSensor().reset_overload()


if __name__ == "__main__":
    unittest.main()
