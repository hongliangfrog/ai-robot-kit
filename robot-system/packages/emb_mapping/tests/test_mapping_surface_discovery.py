"""台面自动发现 + 颜色标定（路线图 A2 / A3）。合成深度图与合成偏色，不依赖仿真。"""

from __future__ import annotations

import unittest

import numpy as np

from emb_core.geometry import Transform
from emb_core.types import CameraFrame, CameraIntrinsics
from emb_mapping.attributes import dominant_color
from emb_mapping.color_calibration import (
    ColorCorrection,
    evaluate,
    fit_color_matrix,
    fit_white_balance,
)
from emb_mapping.surface_discovery import (
    DiscoveryConfig,
    SurfaceCandidate,
    compare,
    discover,
    merge,
)

W, H = 160, 120
K = CameraIntrinsics(W, H, 80.0, 80.0, W / 2, H / 2)


def _look_down(cam_xyz: tuple[float, float, float]) -> Transform:
    """相机光学系（x 右、y 下、z 前）朝正下方：世界系 z 向下 = 相机 z。"""
    R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return Transform(R, np.asarray(cam_xyz, dtype=np.float64))


def render(
    boxes: list[tuple[float, float, float, float, float]], cam=(1.0, 1.0, 2.0)
) -> tuple[CameraFrame, Transform]:
    """俯视渲染：地面 z=0 + 若干水平台面 (x0, y0, x1, y1, z)。返回深度帧与相机位姿。"""
    T = _look_down(cam)
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dx, dy = (us - K.cx) / K.fx, (vs - K.cy) / K.fy
    # 光线方向（世界系）：R @ [dx, dy, 1]
    rx, ry = dx, -dy  # 光线 z 分量恒为 -1（朝下）
    depth = np.full((H, W), cam[2], dtype=np.float64)  # 打到地面
    for x0, y0, x1, y1, z in boxes:
        t = cam[2] - z  # 沿 z 下降到台面的深度
        px, py = cam[0] + rx * t, cam[1] + ry * t
        hit = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1) & (t < depth)
        depth = np.where(hit, t, depth)
    color = np.full((H, W, 3), 128, dtype=np.uint8)
    return CameraFrame(color=color, stamp_s=0.0, depth_m=depth.astype(np.float32), intrinsics=K), T


class SurfaceDiscoveryTest(unittest.TestCase):
    def test_finds_table_and_ignores_floor(self) -> None:
        frame, T = render([(0.6, 0.7, 1.4, 1.3, 0.75)])
        found = discover(frame, T)
        self.assertEqual(len(found), 1)
        s = found[0]
        self.assertAlmostEqual(s.z_m, 0.75, delta=0.01)
        for got, want in zip(s.bounds_xy_m, (0.6, 0.7, 1.4, 1.3), strict=True):
            self.assertAlmostEqual(got, want, delta=0.06)

    def test_two_tables_same_height_are_separate(self) -> None:
        frame, T = render([(0.3, 0.6, 0.8, 1.4, 0.75), (1.2, 0.6, 1.7, 1.4, 0.75)])
        found = discover(frame, T)
        self.assertEqual(len(found), 2)

    def test_different_heights_and_too_small(self) -> None:
        frame, T = render(
            [(0.4, 0.6, 1.0, 1.4, 0.75), (1.2, 0.8, 1.7, 1.3, 0.92), (1.5, 0.4, 1.6, 0.5, 0.5)]
        )
        found = sorted(discover(frame, T), key=lambda s: s.z_m)
        self.assertEqual([round(s.z_m, 2) for s in found], [0.75, 0.92])  # 10 cm 小凳子被过滤

    def test_merge_views(self) -> None:
        a = SurfaceCandidate((0.0, 0.0, 0.5, 0.5), 0.75, 1000, sources=["p1"])
        b = SurfaceCandidate((0.4, 0.0, 1.0, 0.5), 0.76, 1000, sources=["p2"])
        c = SurfaceCandidate((0.0, 0.0, 0.5, 0.5), 0.92, 500)
        m = merge([a, b, c], DiscoveryConfig())
        self.assertEqual(len(m), 2)
        big = max(m, key=lambda s: s.area_m2)
        self.assertEqual(big.bounds_xy_m, (0.0, 0.0, 1.0, 0.5))
        self.assertEqual(sorted(big.sources), ["p1", "p2"])
        cfg = big.to_config(place="table", names=["餐桌"])
        self.assertEqual((cfg["place"], cfg["names"]), ("table", ["餐桌"]))

    def test_compare_with_registered(self) -> None:
        found = [SurfaceCandidate((0.62, 0.71, 1.38, 1.29), 0.752, 100)]
        rows = compare(
            found, {"table": ((0.6, 0.7, 1.4, 1.3), 0.75), "desk": ((3.0, 3.0, 3.5, 3.5), 0.75)}
        )
        self.assertTrue(rows[0]["found"])
        self.assertLessEqual(rows[0]["max_edge_error_m"], 0.03)
        self.assertFalse(rows[1]["found"])


def patch(rgb: tuple[int, int, int], n: int = 200) -> np.ndarray:
    return np.tile(np.array(rgb, dtype=np.uint8), (n, 1))


def cast(px: np.ndarray, gains: tuple[float, float, float]) -> np.ndarray:
    """模拟灯光偏色：每通道乘增益。"""
    return np.clip(px.astype(np.float64) * np.asarray(gains), 0, 255).astype(np.uint8)


TRUE = {
    "red": (217, 51, 51),
    "yellow": (235, 204, 38),
    "green": (51, 178, 76),
    "blue": (51, 102, 217),
    "orange": (242, 128, 25),
    "purple": (140, 64, 191),
    "white": (225, 225, 225),
}


class ColorCalibrationTest(unittest.TestCase):
    def test_white_balance_fixes_warm_light(self) -> None:
        warm = (1.0, 0.85, 0.55)  # 暖光：蓝通道大幅衰减
        samples = [(cast(patch(rgb), warm), name) for name, rgb in TRUE.items()]
        before = evaluate(ColorCorrection(), samples)
        corr = fit_white_balance(cast(patch((204, 204, 204)), warm), (0.8, 0.8, 0.8))
        after = evaluate(corr, samples)
        self.assertLess(before, 0.9)  # 不校正时有判错（例如白色判成黄色）
        self.assertGreaterEqual(after, 0.95)

    def test_color_matrix_with_references(self) -> None:
        cool = (0.75, 0.9, 1.15)
        refs = [
            (cast(patch(TRUE[n]), cool), tuple(v / 255 for v in TRUE[n]))
            for n in ("red", "green", "blue", "white")
        ]
        corr = fit_color_matrix(refs)
        samples = [(cast(patch(rgb), cool), name) for name, rgb in TRUE.items()]
        self.assertGreaterEqual(evaluate(corr, samples), 0.95)

    def test_roundtrip_and_validation(self) -> None:
        corr = fit_white_balance(patch((180, 200, 160)))
        again = ColorCorrection.from_dict(corr.to_dict())
        np.testing.assert_allclose(again.M, corr.M, atol=1e-4)
        self.assertTrue(ColorCorrection.from_dict(None).is_identity)
        from emb_core.errors import ValidationError

        with self.assertRaises(ValidationError):
            fit_white_balance(patch((2, 2, 2)))  # 太暗
        with self.assertRaises(ValidationError):
            fit_white_balance(patch((250, 20, 20)))  # 参考物不是中性色 → 增益离谱
        with self.assertRaises(ValidationError):
            ColorCorrection.from_dict({"matrix": [[1, 0], [0, 1]]})

    def test_identity_is_noop(self) -> None:
        px = patch((217, 51, 51))
        self.assertIs(ColorCorrection().apply(px), px)
        self.assertEqual(dominant_color(ColorCorrection().apply(px)), "red")


if __name__ == "__main__":
    unittest.main()
