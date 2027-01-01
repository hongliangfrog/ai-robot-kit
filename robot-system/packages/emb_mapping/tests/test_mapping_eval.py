from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_core.clock import SimClock
from emb_core.geometry import Transform, rpy_to_matrix
from emb_core.interfaces import Detection, Localizer, SemanticMap, TrackingState
from emb_core.testing.contracts import LocalizerContract, SemanticMapContract
from emb_core.types import BaseVelocity, CameraFrame, CameraIntrinsics
from emb_hal import SimBase
from emb_mapping import (
    ObjectMap,
    OdometryLocalizer,
    Trajectory,
    TrajectoryLocalizer,
    associate,
    ate,
    backproject,
    detection_to_map,
    evaluate,
    evaluate_object_map,
    make_visibility_check,
    project,
    read_tum,
    rpe,
    umeyama,
    write_tum,
)


def circle(n: int = 100, noise: float = 0.0, seed: int = 0) -> Trajectory:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 10, n)
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    for i, ti in enumerate(t):
        poses[i, :3, :3] = rpy_to_matrix(0.0, 0.0, ti * 0.3)
        poses[i, :3, 3] = [math.cos(ti * 0.3) * 2, math.sin(ti * 0.3) * 2, 0.1 * ti]
    poses[:, :3, 3] += rng.normal(scale=noise, size=(n, 3))
    return Trajectory(t, poses)


class TestTrajectoryMetrics(unittest.TestCase):
    def test_umeyama_recovers_sim3(self) -> None:
        rng = np.random.default_rng(2)
        src = rng.normal(size=(50, 3))
        R = rpy_to_matrix(0.3, -0.2, 1.1)
        dst = 2.5 * src @ R.T + np.array([1.0, -2.0, 0.5])
        T, s = umeyama(src, dst, with_scale=True)
        np.testing.assert_allclose(T[:3, :3], R, atol=1e-10)
        self.assertAlmostEqual(s, 2.5, places=10)

    def test_ate_zero_after_rigid_transform(self) -> None:
        gt = circle()
        T = Transform.from_xyz_rpy([3.0, -1.0, 0.2], [0.1, 0.2, 0.9]).matrix()
        est = gt.transformed(T)
        stats, _ = ate(gt, est, "se3")
        self.assertLess(stats.rmse, 1e-9)
        self.assertGreater(ate(gt, est, "none")[0].rmse, 1.0)
        # RPE 与全局刚体变换无关
        rt, rr = rpe(gt, est, delta=5)
        self.assertLess(rt.rmse, 1e-9)
        self.assertLess(rr.rmse, 1e-6)

    def test_sim3_recovers_scale(self) -> None:
        gt = circle()
        est = gt.transformed(np.eye(4), scale=0.5)
        self.assertGreater(ate(gt, est, "se3")[0].rmse, 0.1)
        stats, s = ate(gt, est, "sim3")
        self.assertLess(stats.rmse, 1e-9)
        self.assertAlmostEqual(s, 2.0, places=9)

    def test_ate_matches_noise_level(self) -> None:
        stats, _ = ate(circle(2000), circle(2000, noise=0.01, seed=1), "se3")
        # 三维各向同性高斯噪声：RMSE ≈ sigma * sqrt(3)
        self.assertAlmostEqual(stats.rmse, 0.01 * math.sqrt(3), delta=0.002)

    def test_association_handles_rates_and_gaps(self) -> None:
        gt = circle(200)
        idx = [i for i in range(0, 200, 2) if not 50 <= i < 80]  # 半频 + 一段跟踪丢失
        est = gt.subset(idx)
        shifted = Trajectory(est.stamps_s + 0.003, est.poses)
        m = evaluate(gt, shifted, max_diff_s=0.01)
        self.assertEqual(m.matched, len(idx))
        self.assertAlmostEqual(m.tracking_coverage, len(idx) / 200)
        self.assertLess(m.ate_m.rmse, 1e-9)

    def test_tum_roundtrip(self) -> None:
        gt = circle(20)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.txt"
            write_tum(p, gt)
            back = read_tum(p)
        np.testing.assert_allclose(back.poses, gt.poses, atol=1e-8)
        a, _b = associate(gt, back)
        self.assertEqual(len(a), 20)


class TestProjection(unittest.TestCase):
    K = CameraIntrinsics(640, 480, 500.0, 500.0, 320.0, 240.0)

    def test_backproject_project_inverse(self) -> None:
        p = backproject(400.0, 100.0, 2.0, self.K)
        uv = project(p, self.K)
        assert uv is not None
        self.assertAlmostEqual(uv[0], 400.0)
        self.assertAlmostEqual(uv[1], 100.0)
        self.assertIsNone(project(np.array([0.0, 0.0, -1.0]), self.K))

    def test_detection_to_map(self) -> None:
        depth = np.full((480, 640), 1.5, dtype=np.float32)
        depth[:10] = 0.0  # 无效深度
        frame = CameraFrame(
            np.zeros((480, 640, 3), np.uint8), 0.0, depth_m=depth, intrinsics=self.K
        )
        T_map_cam = Transform.from_xyz_rpy([1.0, 0.0, 0.5], [0.0, 0.0, 0.0])
        p = detection_to_map(Detection("cup", 0.9, (300, 220, 340, 260)), frame, T_map_cam)
        assert p is not None
        np.testing.assert_allclose(p, [1.0, 0.0, 2.0], atol=1e-9)
        no_depth = CameraFrame(np.zeros((480, 640, 3), np.uint8), 0.0, intrinsics=self.K)
        self.assertIsNone(
            detection_to_map(Detection("cup", 0.9, (0, 0, 10, 10)), no_depth, T_map_cam)
        )

    def test_visibility(self) -> None:
        vis = make_visibility_check(Transform.identity(), self.K, max_range_m=3.0)
        self.assertTrue(vis(np.array([0.0, 0.0, 1.0])))  # type: ignore[operator]
        self.assertFalse(vis(np.array([0.0, 0.0, 5.0])))  # type: ignore[operator]
        self.assertFalse(vis(np.array([5.0, 0.0, 1.0])))  # type: ignore[operator]
        depth = np.full((480, 640), 0.5, dtype=np.float32)
        occluded = make_visibility_check(Transform.identity(), self.K, depth=depth)
        self.assertFalse(occluded(np.array([0.0, 0.0, 1.0])))  # type: ignore[operator]


class TestObjectMapContract(SemanticMapContract, unittest.TestCase):
    def make_map(self) -> SemanticMap:
        return ObjectMap()


class TestObjectMap(unittest.TestCase):
    def test_fusion_and_decay(self) -> None:
        m = ObjectMap(association_radius_m=0.2, missing_decay=0.5, min_confidence=0.2)
        a = m.observe("cup", np.array([1.0, 0.0, 0.0]), 0.0, 1.0)
        m.observe("cup", np.array([1.1, 0.0, 0.0]), 1.0, 1.0)
        obj = m.get(a)
        assert obj is not None
        self.assertAlmostEqual(float(obj.position_m[0]), 1.05)
        self.assertEqual(obj.observations, 2)
        self.assertEqual(m.observe("cup", np.array([1.0, 0.0, 0.0]), 2.0, 0.1), -1)  # 低分忽略
        b = m.observe("cup", np.array([3.0, 0.0, 0.0]), 2.0, 0.9)  # 远处：新实例
        self.assertNotEqual(a, b)
        for _ in range(5):
            m.mark_missing(a, 3.0)
        self.assertIsNone(m.get(a))
        self.assertEqual(len(m), 1)

    def test_moved_object_follows(self) -> None:
        m = ObjectMap(association_radius_m=0.3, max_weight=3.0)
        oid = m.observe("cup", np.array([0.0, 0.0, 0.0]), 0.0, 1.0)
        for k in range(20):
            m.observe("cup", np.array([0.2, 0.0, 0.0]), 1.0 + k, 1.0)
        obj = m.get(oid)
        assert obj is not None
        self.assertAlmostEqual(float(obj.position_m[0]), 0.2, delta=0.01)

    def test_prune_and_visible_candidates(self) -> None:
        m = ObjectMap(max_age_s=10.0, missing_decay=0.1, min_confidence=0.3)
        a = m.observe("cup", np.array([0.0, 0.0, 1.0]), 0.0, 1.0)
        m.observe("book", np.array([0.0, 0.0, 9.0]), 5.0, 1.0)
        marked = m.visible_candidates(lambda p: p[2] < 2.0, stamp_s=6.0)
        self.assertEqual(marked, [a])
        self.assertIsNone(m.get(a))
        self.assertEqual(m.prune(100.0), [2])
        self.assertEqual(len(m), 0)

    def test_evaluate_object_map(self) -> None:
        m = ObjectMap()
        m.observe("cup", np.array([1.0, 0.0, 0.0]), 0.0, 1.0)
        m.observe("book", np.array([5.0, 0.0, 0.0]), 0.0, 1.0)
        r = evaluate_object_map(m.query(), [("cup", [1.02, 0.0, 0.0]), ("plate", [2.0, 0.0, 0.0])])
        self.assertAlmostEqual(r["recall"], 0.5)
        self.assertAlmostEqual(r["precision"], 0.5)
        self.assertAlmostEqual(r["mean_error_m"], 0.02)


class TestTrajectoryLocalizerContract(LocalizerContract, unittest.TestCase):
    def make_localizer(self) -> Localizer:
        clock = SimClock()
        loc = TrajectoryLocalizer(circle(), clock=clock)
        clock.advance_s(1.0)
        return loc


class TestLocalizers(unittest.TestCase):
    def test_trajectory_replay_and_lost(self) -> None:
        clock = SimClock()
        gt = circle(11)  # 每秒一个位姿
        loc = TrajectoryLocalizer(gt.subset([0, 1, 2, 8, 9, 10]), clock=clock, gap_lost_s=1.5)
        clock.advance_s(1.5)
        est = loc.latest()
        assert est is not None
        self.assertEqual(est.stamp_s, 1.0)
        self.assertIs(est.state, TrackingState.TRACKING)
        clock.advance_s(3.0)
        est = loc.latest()
        assert est is not None
        self.assertIs(est.state, TrackingState.LOST)
        self.assertTrue(loc.relocalize())

    def test_odometry_localizer(self) -> None:
        clock = SimClock()
        base = SimBase(clock=clock, max_linear_accel_m_s2=100.0, command_timeout_s=5.0)
        loc = OdometryLocalizer(base)
        self.assertIsNone(loc.latest())
        base.connect()
        base.send_velocity(BaseVelocity(vx_m_s=0.2))
        clock.advance_s(1.0)
        est = loc.latest()
        assert est is not None
        self.assertAlmostEqual(float(est.T_map_body[0, 3]), 0.2, delta=0.01)


if __name__ == "__main__":
    unittest.main()
