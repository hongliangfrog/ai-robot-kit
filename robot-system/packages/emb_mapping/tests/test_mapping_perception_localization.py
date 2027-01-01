"""像素 RGB-D 检测与激光扫描匹配定位（合成数据，不依赖仿真）。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.geometry import Transform
from emb_core.types import CameraFrame, CameraIntrinsics, Pose2D
from emb_mapping.occupancy import Box2D, OccupancyGrid
from emb_mapping.rgbd_detector import (
    DetectorConfig,
    Features,
    ObjectCatalog,
    RgbdObjectDetector,
    color_histogram,
    rgb_to_hsv,
)
from emb_mapping.scan_localizer import ScanLocalizerConfig, ScanMatchLocalizer

# ---------------------------------------------------------------- 合成 RGB-D：俯视桌面上的两个物体


K = CameraIntrinsics(160, 120, 140.0, 140.0, 80.0, 60.0)
TABLE_Z = 0.75
CAM_Z = 1.35
# 相机在桌面上方 0.6 m 正对下方：光学 z 朝下（世界 -z），x 朝右（世界 +x），y 朝下（世界 -y）
T_CAM = Transform(np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]), np.array([0.0, 0.0, CAM_Z]))


def render(objects: list[tuple[float, float, float, float, tuple[int, int, int]]]) -> CameraFrame:
    """objects: (cx, cy, half, height, rgb)。返回桌面 + 方块的 RGB-D 帧。"""
    h, w = K.height, K.width
    color = np.full((h, w, 3), (150, 120, 90), np.uint8)  # 木色桌面
    depth = np.full((h, w), CAM_Z - TABLE_Z, np.float32)
    for v in range(h):
        for u in range(w):
            # 桌面上的世界点
            x = (u + 0.5 - K.cx) / K.fx * (CAM_Z - TABLE_Z)
            y = -(v + 0.5 - K.cy) / K.fy * (CAM_Z - TABLE_Z)
            for cx, cy, half, height, rgb in objects:
                top = CAM_Z - (TABLE_Z + height)
                xt = (u + 0.5 - K.cx) / K.fx * top
                yt = -(v + 0.5 - K.cy) / K.fy * top
                if abs(xt - cx) <= half and abs(yt - cy) <= half:
                    color[v, u] = rgb
                    depth[v, u] = top
            _ = (x, y)
    return CameraFrame(color, 0.0, depth_m=depth, intrinsics=K)


RED, BLUE = (215, 50, 50), (50, 100, 215)


class ColorTest(unittest.TestCase):
    def test_hsv_and_histogram(self) -> None:
        hsv = rgb_to_hsv(np.array([[255, 0, 0], [0, 0, 255], [128, 128, 128]], np.uint8))
        self.assertAlmostEqual(float(hsv[0, 0]), 0.0)
        self.assertAlmostEqual(float(hsv[1, 0]), 2 / 3, places=6)
        self.assertLess(float(hsv[2, 1]), 0.01)  # 灰色饱和度 0
        h = color_histogram(hsv)
        self.assertAlmostEqual(float(h.sum()), 1.0)
        self.assertAlmostEqual(float(h[-1]), 1 / 3)  # 灰色格


class RgbdDetectorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = render([(-0.08, 0.0, 0.015, 0.03, RED), (0.08, 0.03, 0.03, 0.02, BLUE)])
        self.det = RgbdObjectDetector(ObjectCatalog(), lambda: T_CAM, DetectorConfig(min_pixels=4))

    def test_support_plane_and_candidates(self) -> None:
        cands = self.det.candidates(self.frame)
        self.assertEqual(len(cands), 2)
        sizes = sorted(float(f.size_m[0]) for f, _, _ in cands)
        self.assertAlmostEqual(sizes[0], 0.03, delta=0.012)
        self.assertAlmostEqual(sizes[1], 0.06, delta=0.015)
        heights = sorted(float(f.height_m) for f, _, _ in cands)
        self.assertAlmostEqual(heights[0], 0.02, delta=0.005)
        self.assertAlmostEqual(heights[1], 0.03, delta=0.005)

    def test_learn_and_classify(self) -> None:
        cands = self.det.candidates(self.frame)
        samples = []
        for f, _m, _ in cands:
            label = "cube" if f.size_m[0] < 0.045 else "tray"
            samples.append((label, f))
        cat = ObjectCatalog(max_distance=0.6)
        cat.fit(samples)
        self.det.catalog = cat
        dets = self.det.detect(self.frame)
        self.assertEqual(sorted(d.label for d in dets), ["cube", "tray"])
        for d in dets:
            self.assertGreater(d.score, 0.4)
            self.assertIsNotNone(d.mask)
        # 没见过的颜色 + 尺寸 → unknown
        green = render([(0.0, 0.0, 0.045, 0.06, (40, 200, 60))])
        self.assertEqual([d.label for d in self.det.detect(green)], ["unknown"])

    def test_catalog_roundtrip(self) -> None:
        cat = ObjectCatalog()
        cat.fit([("a", Features(np.ones(49) / 49, np.array([0.03, 0.03, 0.03]), 0.03, 0.9))])
        back = ObjectCatalog.from_dict(cat.to_dict())
        self.assertEqual(back.prototypes[0].label, "a")
        np.testing.assert_allclose(back.prototypes[0].size_m, [0.03, 0.03, 0.03])


# ---------------------------------------------------------------- 扫描匹配定位


def room() -> OccupancyGrid:
    boxes = [
        Box2D(2.0, -0.05, 2.1, 0.05),
        Box2D(2.0, 4.05, 2.1, 0.05),
        Box2D(-0.05, 2.0, 0.05, 2.1),
        Box2D(4.05, 2.0, 0.05, 2.1),
        Box2D(1.0, 3.0, 0.3, 0.2),
        Box2D(3.0, 1.2, 0.2, 0.4, 0.3),  # 不对称的家具，消除歧义
    ]
    return OccupancyGrid.from_boxes(boxes, [-0.2, -0.2, 4.2, 4.2], 0.05)


def raycast(
    grid: OccupancyGrid, pose: Pose2D, angles: np.ndarray, max_r: float = 6.0
) -> np.ndarray:
    out = np.full(angles.shape, np.inf)
    for i, a in enumerate(angles):
        th = pose.yaw_rad + a
        for r in np.arange(0.05, max_r, 0.01):
            if not grid.is_free(pose.x_m + r * math.cos(th), pose.y_m + r * math.sin(th)):
                out[i] = r
                break
    return out


class ScanLocalizerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = room()
        self.true = Pose2D(2.0, 2.2, 0.4)
        self.angles = np.linspace(-math.pi, math.pi, 120, endpoint=False)
        self.ranges = raycast(self.grid, self.true, self.angles)
        self.odom = Pose2D(0.0, 0.0, 0.0)  # 里程计原点任意

    def loc(self, initial: Pose2D) -> ScanMatchLocalizer:
        return ScanMatchLocalizer(
            self.grid,
            lambda: self.odom,
            lambda: (self.angles, self.ranges),
            lambda: 0.0,
            ScanLocalizerConfig(sigma_m=0.08),
            initial,
        )

    def test_local_correction(self) -> None:
        loc = self.loc(Pose2D(self.true.x_m + 0.08, self.true.y_m - 0.06, self.true.yaw_rad + 0.05))
        p = loc.update(force=True)
        self.assertLess(math.hypot(p.x_m - self.true.x_m, p.y_m - self.true.y_m), 0.03)
        self.assertLess(abs(p.yaw_rad - self.true.yaw_rad), 0.02)
        self.assertGreater(loc.last_score, 0.7)
        self.assertEqual(len(loc.corrections), 1)

    def test_relocalize_from_far(self) -> None:
        loc = self.loc(Pose2D(self.true.x_m + 0.6, self.true.y_m - 0.5, self.true.yaw_rad + 0.9))
        self.assertTrue(loc.relocalize())
        p = loc.predicted()
        self.assertLess(math.hypot(p.x_m - self.true.x_m, p.y_m - self.true.y_m), 0.05)

    def test_rejects_bad_scan(self) -> None:
        loc = self.loc(self.true)
        self.ranges = np.full_like(self.ranges, 0.3)  # 被遮挡（贴着一个大箱子）：与地图不符
        before = loc.predicted()
        p = loc.update(force=True)
        self.assertEqual((p.x_m, p.y_m), (before.x_m, before.y_m))
        self.assertEqual(loc.rejections, 1)


if __name__ == "__main__":
    unittest.main()
