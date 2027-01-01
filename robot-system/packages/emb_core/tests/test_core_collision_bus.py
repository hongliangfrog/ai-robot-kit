"""碰撞几何 + 时间戳总线（差距 §2）。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.bus import Bus
from emb_core.collision import (
    ArmCollisionModel,
    Box,
    Capsule,
    CollisionWorld,
    Sphere,
    capsule_distance,
    point_box_distance,
    segment_box_distance,
    segment_segment_distance,
)
from emb_core.geometry import Transform
from emb_core.kinematics import KinematicChain, RevoluteJoint
from emb_core.types import Pose2D


def v(*x: float) -> np.ndarray:
    return np.array(x, dtype=float)


def planar_arm() -> KinematicChain:
    """两节平面臂：绕 z 转，连杆各 0.2 m（沿 x）。"""
    j1 = RevoluteJoint("j1", Transform.identity(), v(0, 0, 1))
    j2 = RevoluteJoint("j2", Transform(np.eye(3), v(0.2, 0, 0)), v(0, 0, 1))
    return KinematicChain("planar", (j1, j2), Transform(np.eye(3), v(0.2, 0, 0)))


class GeometryTest(unittest.TestCase):
    def test_segment_segment(self) -> None:
        self.assertAlmostEqual(
            segment_segment_distance(v(0, 0, 0), v(1, 0, 0), v(0, 1, 0), v(1, 1, 0)), 1.0
        )
        self.assertAlmostEqual(
            segment_segment_distance(v(0, 0, 0), v(1, 0, 0), v(0.5, -1, 1), v(0.5, 1, 1)), 1.0
        )
        self.assertAlmostEqual(
            segment_segment_distance(v(0, 0, 0), v(1, 0, 0), v(2, 0, 0), v(3, 0, 0)), 1.0
        )
        self.assertAlmostEqual(
            segment_segment_distance(v(0, 0, 0), v(0, 0, 0), v(0, 3, 4), v(0, 3, 4)), 5.0
        )

    def test_point_box_signed(self) -> None:
        b = Box(v(0, 0, 0), v(1, 1, 1))
        self.assertAlmostEqual(point_box_distance(v(2, 0.5, 0.5), b), 1.0)
        self.assertAlmostEqual(point_box_distance(v(0.5, 0.5, 0.9), b), -0.1)
        self.assertAlmostEqual(point_box_distance(v(2, 2, 0.5), b), math.sqrt(2))

    def test_segment_box_and_capsule(self) -> None:
        table = Box.from_center([0, 0, 0], [0.5, 0.5, 0.02], "table")
        self.assertAlmostEqual(
            segment_box_distance(v(-1, 0, 0.12), v(1, 0, 0.12), table), 0.10, places=4
        )
        c = Capsule(v(-1, 0, 0.12), v(1, 0, 0.12), 0.03)
        self.assertAlmostEqual(capsule_distance(c, table), 0.07, places=4)
        self.assertAlmostEqual(
            capsule_distance(c, Sphere(v(0, 0, 0.3), 0.05)), 0.18 - 0.03 - 0.05, places=6
        )
        self.assertLess(capsule_distance(Capsule(v(0, 0, 0), v(0, 0, 0.5), 0.02), table), 0)  # 穿透

    def test_arm_model_and_world(self) -> None:
        m = ArmCollisionModel(planar_arm(), radii_m=[0.02, 0.02, 0.02], skip_first=0)
        pts = m.joint_points([0.0, 0.0])
        np.testing.assert_allclose(pts[-1], [0.4, 0, 0], atol=1e-12)
        np.testing.assert_allclose(m.joint_points([math.pi / 2, 0.0])[-1], [0, 0.4, 0], atol=1e-12)
        w = CollisionWorld(margin_m=0.01)
        w.add_box([0.3, 0.0, 0.0], [0.02, 0.02, 0.1], "post")
        self.assertTrue(w.in_collision(m.capsules([0.0, 0.0])))
        self.assertFalse(w.in_collision(m.capsules([math.pi / 2, 0.0])))
        self.assertFalse(w.in_collision(m.capsules([0.0, 0.0]), ignore=["post"]))


class BusTest(unittest.TestCase):
    def test_publish_subscribe_latest_and_at(self) -> None:
        bus = Bus(default_capacity=5)
        got: list[float] = []
        unsub = bus.subscribe("scan", lambda m: got.append(m.stamp_s))
        rec: list[str] = []
        bus.add_recorder(lambda m: rec.append(m.topic))
        for t in (1.0, 2.0, 3.0):
            bus.publish("scan", {"t": t}, t)
        bus.publish("scan", {"t": 2.5}, 2.5)  # 乱序到达
        self.assertEqual([m.stamp_s for m in bus.history("scan")], [1.0, 2.0, 2.5, 3.0])
        self.assertEqual(bus.latest("scan").stamp_s, 3.0)
        self.assertEqual(bus.at("scan", 2.4).stamp_s, 2.5)
        self.assertIsNone(bus.at("scan", 10.0, max_dt_s=0.5))
        unsub()
        bus.publish("scan", {}, 4.0)
        self.assertEqual(got, [1.0, 2.0, 3.0, 2.5])
        self.assertEqual(len(rec), 5)
        for t in range(10):
            bus.publish("scan", {}, 10.0 + t)
        self.assertEqual(len(bus.history("scan")), 5)  # 环形缓冲

    def test_pose_interpolation_and_bad_subscriber(self) -> None:
        bus = Bus()
        bus.publish("pose", Pose2D(0, 0, math.pi - 0.1), 0.0)
        bus.publish("pose", Pose2D(1, 2, -math.pi + 0.1), 1.0)
        self.assertIsNone(
            bus.interpolate_pose("pose", 0.5)
        )  # 默认 max_gap_s = 0.5，间隔 1 s 不插值
        p = bus.interpolate_pose("pose", 0.5, max_gap_s=2.0)
        self.assertAlmostEqual(p.x_m, 0.5)
        self.assertAlmostEqual(p.y_m, 1.0)
        self.assertAlmostEqual(abs(p.yaw_rad), math.pi, places=6)  # 走最短角，不是绕一圈
        self.assertIsNone(bus.interpolate_pose("pose", 2.0))
        bus.subscribe("x", lambda m: 1 / 0)
        bus.publish("x", 1, 0.0)  # 订阅者异常不影响发布
        self.assertEqual(bus.errors, 1)


if __name__ == "__main__":
    unittest.main()
