"""迭代 v59 ~ v63：传感器几何。"""

from __future__ import annotations

import copy
import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


class SensorGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from emb_core.hardware import HardwareSpec

        cls.spec = HardwareSpec.load(ROOT / "configs" / "hardware" / "wheeled_humanoid.yaml")

    def test_camera_sees_workspace_front(self) -> None:
        """头部相机能看到手臂正前方 0.75 m 高台面的一段（操作前感知的前提）。"""
        from emb_core.sensor_geometry import table_coverage

        cov = table_coverage(self.spec, 0.75)
        self.assertIsNotNone(cov)
        near, far = cov
        tcp_x = self.spec.arm_chain("left", from_chassis=True).forward(np.zeros(5)).translation_m[0]
        self.assertLess(near, tcp_x)  # 手臂零位 TCP 的前向距离在可见区间内
        self.assertGreater(far, tcp_x)

    def test_camera_does_not_see_behind(self) -> None:
        from emb_core.sensor_geometry import camera_covers

        self.assertFalse(bool(camera_covers(self.spec, [[-1.0, 0.0, 0.8]])[0]))
        self.assertFalse(bool(camera_covers(self.spec, [[1.0, 0.0, 5.0]])[0]))  # 太高（视场外）

    def test_lidar_blind(self) -> None:
        from emb_core.sensor_geometry import lidar_blind_height

        self.assertEqual(lidar_blind_height(self.spec), (0.0, 0.25))

    def test_self_occlusion(self) -> None:
        from emb_core.hardware import HardwareSpec
        from emb_core.sensor_geometry import lidar_self_occlusion

        self.assertEqual(lidar_self_occlusion(self.spec), [])  # 激光在躯干下方：无自遮挡
        d = copy.deepcopy(self.spec.raw)
        d["base"]["lidar"]["z_m"] = 0.40  # 装到躯干高度、躯干前方 0.12 m
        d["base"]["lidar"]["x_m"] = 0.12
        occ = lidar_self_occlusion(HardwareSpec.from_dict(d))
        self.assertEqual(len(occ), 1, occ)
        a, b = occ[0]
        self.assertGreater(a, b)  # 跨 ±180°：正后方
        width = (180 - a) + (b + 180)
        self.assertGreater(width, 20)
        self.assertLess(width, 180)

    def test_extrinsic_deviation(self) -> None:
        from emb_core.geometry import Transform
        from emb_core.sensor_geometry import extrinsic_deviation

        A = Transform.from_xyz_rpy([0.1, 0, 1.0], [0, 0.6, 0])
        B = Transform.from_xyz_rpy([0.12, 0, 1.0], [0, 0.6 + math.radians(2), 0])
        dt, da = extrinsic_deviation(A, B)
        self.assertAlmostEqual(dt, 0.02, places=6)
        self.assertAlmostEqual(da, 2.0, places=3)


if __name__ == "__main__":
    unittest.main()
