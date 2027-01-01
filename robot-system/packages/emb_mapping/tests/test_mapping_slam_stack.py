"""SLAM 与多传感器（docs/history/slam-sensors-plan.md）：全部用合成数据（已知真值）。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.types import Pose2D


class TimeSyncTest(unittest.TestCase):
    def test_clock_fit_and_delay(self) -> None:
        from emb_mapping.time_sync import ClockSync, Interpolator, estimate_delay

        rng = np.random.default_rng(0)
        cs = ClockSync(bucket_s=1.0)
        for k in range(300):
            dev = k * 0.1
            cs.add(dev, 1.00005 * dev + 3.0 + 0.002 + abs(rng.normal(0, 0.004)))
        self.assertAlmostEqual(cs.drift_ppm, 50.0, delta=15.0)
        self.assertAlmostEqual(cs.to_host(10.0) - (1.00005 * 10 + 3.0), 0.002, delta=0.003)
        t = np.arange(0, 20, 0.01)
        sig = np.sin(t * 2.1) + 0.5 * np.sin(t * 5.3)
        delayed = np.interp(t - 0.037, t, sig)
        self.assertAlmostEqual(estimate_delay(sig, delayed, 0.01), 0.037, delta=0.004)
        it = Interpolator(angle_idx=(1,))
        it.add(0.0, [0.0, math.pi - 0.1])
        it.add(1.0, [2.0, -math.pi + 0.1])
        v = it.at(0.5)
        assert v is not None
        self.assertAlmostEqual(v[0], 1.0)
        self.assertAlmostEqual(abs(v[1]), math.pi, delta=1e-6)  # 走最短弧跨过 ±π
        self.assertIsNone(it.at(2.0))


class ImuTest(unittest.TestCase):
    def test_static_calibration_and_preintegration(self) -> None:
        from emb_mapping.imu import Preintegrator, calibrate_static, detect_static, gravity_align

        rng = np.random.default_rng(0)
        gyro = np.concatenate([0.01 + rng.normal(0, 0.001, 100), 0.5 + rng.normal(0, 0.05, 100)])
        acc = np.tile([0.1, 0.0, 9.8], (200, 1)) + rng.normal(0, 0.01, (200, 3))
        acc[100:] += rng.normal(0, 0.5, (100, 3))
        st = detect_static(gyro, acc, window=20)
        self.assertGreater(st[:80].mean(), 0.9)
        self.assertLess(st[120:].mean(), 0.1)
        cal = calibrate_static(gyro[:100], acc[:100])
        self.assertAlmostEqual(float(cal.gyro_bias[0]), 0.01, delta=0.001)
        R = gravity_align(acc[:100].mean(0))
        self.assertTrue(
            np.allclose(
                R @ (acc[:100].mean(0) / np.linalg.norm(acc[:100].mean(0))), [0, 0, 1], atol=1e-6
            )
        )
        pre = Preintegrator(gyro_bias=0.0)
        for _ in range(100):  # 1 s，角速度 0.5 rad/s，前向加速度 0.2
            pre.integrate(0.5, np.array([0.2, 0.0]), 0.01)
        self.assertAlmostEqual(pre.dyaw, 0.5, delta=1e-6)
        dyaw_c, _, _ = pre.corrected(0.1)  # 零偏改成 0.1 → Δyaw 少 0.1
        self.assertAlmostEqual(dyaw_c, 0.4, delta=1e-6)
        self.assertTrue(np.all(np.diag(pre.cov) >= 0))


class IcpTest(unittest.TestCase):
    def test_icp_recovers_motion_and_detects_corridor(self) -> None:
        from emb_mapping import sim_sensors as ss
        from emb_mapping.lidar import icp_point_to_line, to_points, transform

        w = ss.World.rooms()
        p0, p1 = Pose2D(2.8, 1.0, 0.1), Pose2D(3.0, 1.1, 0.2)
        a, r0 = ss.scan(w, p0, 360, 0.005)
        _, r1 = ss.scan(w, p1, 360, 0.005)
        ref = transform(to_points(a, r0), p0)
        res = icp_point_to_line(to_points(a, r1), ref, Pose2D(2.9, 1.0, 0.15))
        self.assertTrue(res.converged)
        self.assertLess(math.hypot(res.pose.x_m - p1.x_m, res.pose.y_m - p1.y_m), 0.02)
        self.assertLess(abs(res.pose.yaw_rad - p1.yaw_rad), 0.01)
        self.assertFalse(res.degenerate)
        cw = ss.World.corridor()
        q0, q1 = Pose2D(5.0, 1.0, 0.0), Pose2D(5.3, 1.0, 0.0)
        a, c0 = ss.scan(cw, q0, 360, 0.005, max_range=4.0)
        _, c1 = ss.scan(cw, q1, 360, 0.005, max_range=4.0)
        res = icp_point_to_line(
            to_points(a, c1), transform(to_points(a, c0), q0), Pose2D(5.0, 1.0, 0.0)
        )
        self.assertTrue(res.degenerate)
        assert res.degenerate_dir is not None
        self.assertGreater(abs(res.degenerate_dir[0]), 0.9)  # 沿走廊（x）方向退化

    def test_deskew_static_is_identity(self) -> None:
        from emb_mapping.lidar import deskew, to_points

        a = np.linspace(-math.pi, math.pi, 90, endpoint=False)
        r = np.full(90, 2.0)
        self.assertTrue(np.allclose(deskew(a, r, (0.0, 0.0, 0.0)), to_points(a, r)))
        moved = deskew(a, r, (0.3, 0.0, 0.0))
        self.assertFalse(np.allclose(moved, to_points(a, r)))


class PoseGraphTest(unittest.TestCase):
    def test_loop_closure_corrects_drift_and_rejects_outlier(self) -> None:
        from emb_mapping.pose_graph import PoseGraph

        truth = [
            Pose2D(
                math.cos(k * math.pi / 8) * 2,
                math.sin(k * math.pi / 8) * 2,
                k * math.pi / 8 + math.pi / 2,
            )
            for k in range(17)
        ]
        rng = np.random.default_rng(0)
        g = PoseGraph()
        est = truth[0]
        g.add_node(0, est, fixed=True)
        for k in range(1, 17):
            rel = truth[k - 1].inverse().compose(truth[k])
            noisy = Pose2D(
                rel.x_m + rng.normal(0, 0.03), rel.y_m + rng.normal(0, 0.03), rel.yaw_rad + 0.02
            )
            est = est.compose(noisy)
            g.add_node(k, est)
            g.add_edge(k - 1, k, noisy)
        err0 = math.hypot(g.pose(16).x_m - truth[16].x_m, g.pose(16).y_m - truth[16].y_m)
        g.add_edge(
            16, 0, truth[16].inverse().compose(truth[0]), np.diag([1000, 1000, 4000]), "loop"
        )
        g.add_edge(8, 2, Pose2D(3.0, 3.0, 1.0), np.diag([1000, 1000, 4000]), "loop")  # 错误回环
        g.optimize(30)
        bad = g.outliers()
        self.assertTrue(any(e.i == 8 and e.j == 2 for e in bad))
        for e in bad:
            e.active = False
        g.optimize(30)
        err1 = math.hypot(g.pose(16).x_m - truth[16].x_m, g.pose(16).y_m - truth[16].y_m)
        self.assertLess(err1, err0)
        self.assertLess(err1, 0.1)


class MclTest(unittest.TestCase):
    def test_global_localization_converges(self) -> None:
        from emb_mapping import sim_sensors as ss
        from emb_mapping.mcl import McConfig, ParticleFilter
        from emb_mapping.occupancy import OccupancyGrid

        w = ss.World.rooms()
        g = OccupancyGrid.empty([-0.5, -0.5, 8.5, 6.5], 0.05)
        for x0, y0, x1, y1 in w.segments:
            n = int(max(abs(x1 - x0), abs(y1 - y0)) / 0.02) + 1
            for t in np.linspace(0, 1, n):
                ix, iy = g.world_to_cell(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                if g.in_bounds(ix, iy):
                    g.grid[iy, ix] = 1
        truth = ss.trajectory_loop(120)[20:70]
        pf = ParticleFilter(g, McConfig(particles=1500, beams=40), seed=1)
        pf.init_at(Pose2D(truth[0].x_m + 0.3, truth[0].y_m - 0.2, truth[0].yaw_rad + 0.2), 0.4, 0.3)
        rng = np.random.default_rng(0)
        for i, p in enumerate(truth):
            if i:
                pf.motion(truth[i - 1], p)
            a, r = ss.scan(w, p, 180, 0.01, rng=rng)
            pf.observe(a, r)
        est, _, conv = pf.estimate()
        self.assertTrue(conv)
        self.assertLess(math.hypot(est.x_m - truth[-1].x_m, est.y_m - truth[-1].y_m), 0.15)


class MultiEkfTest(unittest.TestCase):
    def test_fusion_bias_gate_and_delayed(self) -> None:
        from emb_mapping.multi_ekf import MultiEkf

        f = MultiEkf()
        f.reset(Pose2D(0, 0, 0), 0.0)
        for k in range(1, 101):
            t = k * 0.05
            f.predict(t)
            f.update_wheel(0.2, 0.0, 0.1)
            f.update_gyro(0.1 + 0.02)  # 陀螺零偏 0.02
        self.assertAlmostEqual(float(f.x[6]), 0.02, delta=0.01)
        self.assertFalse(f.update_pose(Pose2D(50.0, 50.0, 0.0)))  # 离谱观测被门限拒绝
        self.assertEqual(f.rejected.get("pose"), 1)
        p_before = f.pose
        ok = f.update_pose(
            Pose2D(p_before.x_m + 0.05, p_before.y_m, p_before.yaw_rad), stamp_s=f.t - 0.2
        )
        self.assertTrue(ok)  # 延迟 0.2 s 的观测回滚重放
        self.assertNotAlmostEqual(f.pose.x_m, p_before.x_m, places=4)
        info = np.diag([0.0, 400.0, 1000.0])  # 退化：x 方向不约束
        x0 = f.pose.x_m
        f.update_pose_partial(Pose2D(x0 + 1.0, f.pose.y_m, f.pose.yaw_rad), info)
        self.assertAlmostEqual(f.pose.x_m, x0, delta=1e-6)


class VisualOdometryTest(unittest.TestCase):
    def test_rigid_ransac_from_3d_points(self) -> None:
        from emb_mapping.calibration import exp_so3
        from emb_mapping.visual_odometry import VoConfig, ransac_rigid

        rng = np.random.default_rng(0)
        P = rng.uniform(-1, 1, (80, 3)) + [0, 0, 3]
        T = np.eye(4)
        T[:3, :3] = exp_so3(np.array([0.02, -0.05, 0.1]))
        T[:3, 3] = [0.1, -0.05, 0.2]
        Q = P @ T[:3, :3].T + T[:3, 3] + rng.normal(0, 0.003, P.shape)
        Q[:15] += rng.uniform(-0.5, 0.5, (15, 3))  # 外点
        res = ransac_rigid(P, Q, VoConfig(inlier_m=0.02))
        self.assertTrue(res.ok)
        self.assertGreaterEqual(res.inliers, 60)
        self.assertTrue(np.allclose(res.T[:3, 3], T[:3, 3], atol=0.01))

    def test_corners_describe_match_on_shifted_texture(self) -> None:
        from emb_mapping.visual_odometry import VoConfig, corners, describe, match

        rng = np.random.default_rng(1)
        img = (rng.random((120, 160)) > 0.5).astype(float)
        img = np.kron(img[:30, :40], np.ones((4, 4))) * 255
        shifted = np.roll(img, (3, 5), axis=(0, 1))
        cfg = VoConfig()
        p1, p2 = corners(img, cfg), corners(shifted, cfg)
        d1, d2 = describe(img, p1, cfg.patch), describe(shifted, p2, cfg.patch)
        raw = match(d1, d2, cfg.ratio)  # 只看外观：块状纹理重复，有误匹配
        m = match(d1, d2, cfg.ratio, p1, p2, cfg.max_disp_px)  # + 运动一致性
        self.assertGreater(len(m), 20)
        d = p2[m[:, 1]] - p1[m[:, 0]]
        self.assertGreater(np.mean(np.all(d == [5, 3], axis=1)), 0.95)
        self.assertLessEqual(len(m), len(raw))


class CalibrationTest(unittest.TestCase):
    def test_hand_eye_and_lidar_extrinsic(self) -> None:
        from emb_mapping.calibration import exp_so3, hand_eye, lidar_extrinsic_2d

        rng = np.random.default_rng(0)
        X = np.eye(4)
        X[:3, :3] = exp_so3(np.array([0.1, 0.2, -0.3]))
        X[:3, 3] = [0.05, -0.02, 0.1]
        As, Bs = [], []
        for _ in range(8):
            A = np.eye(4)
            A[:3, :3] = exp_so3(rng.normal(0, 0.5, 3))
            A[:3, 3] = rng.normal(0, 0.2, 3)
            As.append(A)
            Bs.append(np.linalg.inv(X) @ A @ X)
        Xe, re, te = hand_eye(As, Bs)
        self.assertLess(re, 1e-6)
        self.assertTrue(np.allclose(Xe, X, atol=1e-6))
        Xl = Pose2D(0.1, 0.02, 0.05)
        odom = [
            Pose2D(0.5, 0, 0),
            Pose2D(0, 0, 1.0),
            Pose2D(0.3, 0.1, 0.5),
            Pose2D(0.4, 0, 0),
            Pose2D(0, 0, -0.8),
        ]
        icp = [Xl.inverse().compose(o).compose(Xl) for o in odom]
        est, res = lidar_extrinsic_2d(odom, icp)
        self.assertAlmostEqual(est.yaw_rad, 0.05, delta=1e-3)
        self.assertAlmostEqual(est.x_m, 0.1, delta=1e-3)
        self.assertLess(res, 1e-3)


class GraphSlamTest(unittest.TestCase):
    def test_small_loop_beats_odometry(self) -> None:
        from emb_mapping import sim_sensors as ss
        from emb_mapping.graph_slam import GraphSlam, GraphSlamConfig
        from emb_mapping.loop_closure import ScanContextConfig

        rng = np.random.default_rng(0)
        w = ss.World.rooms()
        truth = ss.trajectory_loop(220)
        odom = ss.odometry(truth, 0.04, 0.02, rng)
        slam = GraphSlam(
            GraphSlamConfig(scan_context=ScanContextConfig(exclude_recent=15)), truth[0]
        )
        idx = []
        for i, (t, o) in enumerate(zip(truth, odom)):
            a, r = ss.scan(w, t, 180, 0.01, rng=rng)
            if slam.add_scan(o, a, r):
                idx.append(i)
        slam.optimize()
        est = slam.trajectory()
        e_slam = math.hypot(est[-1].x_m - truth[idx[-1]].x_m, est[-1].y_m - truth[idx[-1]].y_m)
        e_odom = math.hypot(
            odom[idx[-1]].x_m - truth[idx[-1]].x_m, odom[idx[-1]].y_m - truth[idx[-1]].y_m
        )
        self.assertLess(e_slam, e_odom)
        grid = slam.build_map()
        self.assertGreater(int(grid.grid.sum()), 100)
        s2 = GraphSlam.from_dict(slam.to_dict())
        self.assertEqual(len(s2.kfs), len(slam.kfs))


if __name__ == "__main__":
    unittest.main()
