"""楼宇网关的降级表（docs/history/integration-readiness-round2-todo.md #3，对应旧待办 P2-4）。

`attach_floors` 应该在三种情况下给出可区分的状态：未配置多楼层 / 配置了多楼层但没填 building.url /
填了但密钥不足导致客户端建立失败 / 客户端建立成功。用最小 `FloorSet` 配置，mock 掉需要读磁盘的
`OccupancyGrid.from_pgm`，不依赖真实地图文件。
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

FLOOR_CFG = {
    "floors": {"1F": {"map": "maps/1f.yaml", "places": {"home": {"x_m": 0.0, "y_m": 0.0}}}},
    "initial": "1F",
}


class AttachFloorsGatewayTest(unittest.TestCase):
    def _service(self):  # type: ignore[no-untyped-def]
        agent = SimpleNamespace(navigate=lambda t: None, manip=SimpleNamespace(stow=lambda: None))
        return SimpleNamespace(agent=agent)

    def _attach(self, cfg):  # type: ignore[no-untyped-def]
        from emb_apps.product import attach_floors

        service = self._service()
        with mock.patch(
            "emb_mapping.occupancy.OccupancyGrid.from_pgm",
            return_value=SimpleNamespace(fill_box=lambda b: None),
        ):
            attach_floors(service, cfg, Path("configs"))  # 地图读取已 mock，路径只用于拼接
        return service.floor_exec

    def test_no_building_url_leaves_unconfigured(self) -> None:
        fx = self._attach({**FLOOR_CFG})
        self.assertFalse(fx.gateway_configured)
        self.assertFalse(fx.gateway_connected)

    def test_bad_secret_marks_error_not_silent_success(self) -> None:
        env = dict(os.environ)
        env.pop("EMB_BUILDING_SECRET", None)
        with mock.patch.dict(os.environ, env, clear=True):
            fx = self._attach(
                {**FLOOR_CFG, "building": {"url": "https://gw.local", "robot_id": "r1"}}
            )
        self.assertTrue(fx.gateway_configured)
        self.assertFalse(fx.gateway_connected)
        self.assertIn("楼宇网关密钥", fx.gateway_error)
        self.assertIsNone(fx.elevator)

    def test_valid_secret_marks_connected(self) -> None:
        with mock.patch.dict(os.environ, {"EMB_BUILDING_SECRET": "0123456789abcdef"}):
            fx = self._attach(
                {**FLOOR_CFG, "building": {"url": "https://gw.local", "robot_id": "r1"}}
            )
        self.assertTrue(fx.gateway_configured)
        self.assertTrue(fx.gateway_connected)
        self.assertEqual(fx.gateway_error, "")
        self.assertIsNotNone(fx.elevator)


if __name__ == "__main__":
    unittest.main()
