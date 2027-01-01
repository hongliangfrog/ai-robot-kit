"""融合定位（差距 v7 G2）：包装扫描匹配定位器，EKF 给出置信度与丢失判断。"""

from __future__ import annotations

import unittest

from emb_core.types import Pose2D
from emb_mapping.fused_localizer import FusedLocalizer


class _Inner:
    """扫描匹配定位器替身：按脚本返回位姿，`good` 时追加一次校正（= 有新激光观测）。"""

    def __init__(self) -> None:
        self.pose = Pose2D(0, 0, 0)
        self.corrections: list[tuple[float, float, float]] = []
        self.last_score = 0.9
        self.good = True
        self.relocalized = 0

    def pose2d(self) -> Pose2D:
        if self.good:
            self.corrections.append((0.0, 0.0, 0.0))
        return self.pose

    def set_pose(self, p: Pose2D) -> None:
        self.pose = p

    def predicted(self) -> Pose2D:
        return self.pose

    def relocalize(self, c=None) -> bool:  # type: ignore[no-untyped-def]
        self.relocalized += 1
        return True


class FusedLocalizerTest(unittest.TestCase):
    def test_tracks_confidence_and_passthrough(self) -> None:
        inner = _Inner()
        odom = [Pose2D(0, 0, 0)]
        f = FusedLocalizer(inner, lambda: odom[0])
        f.set_pose(Pose2D(0, 0, 0))
        for k in range(1, 50):
            odom[0] = Pose2D(0.02 * k, 0, 0)
            inner.pose = Pose2D(0.02 * k, 0, 0)
            p = f.pose2d()
            self.assertEqual(p, inner.pose)  # 导航位姿不变（行为兼容）
        self.assertFalse(f.lost)
        self.assertGreater(f.confidence, 0.5)
        self.assertEqual(f.last_score, 0.9)  # 未知属性透传
        self.assertTrue(f.relocalize([Pose2D(0, 0, 0)]))
        self.assertEqual(inner.relocalized, 1)

    def test_lost_when_scans_disagree(self) -> None:
        inner = _Inner()
        odom = [Pose2D(0, 0, 0)]
        f = FusedLocalizer(inner, lambda: odom[0])
        f.set_pose(Pose2D(0, 0, 0))
        for k in range(1, 20):
            odom[0] = Pose2D(0.02 * k, 0, 0)
            inner.pose = Pose2D(3.0, 3.0, 1.0)  # 激光匹配到了完全错误的位置
            f.pose2d()
        self.assertTrue(f.lost)
        self.assertTrue(f.health.consecutive_rejections >= 8)


if __name__ == "__main__":
    unittest.main()
