"""激光建图（合成房间）与外参 / 标定算法（纯 numpy）。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_core.types import Pose2D
from emb_mapping.grid_mapper import GridMapper, MapperConfig, bresenham
from emb_mapping.occupancy import Box2D, OccupancyGrid


def room() -> OccupancyGrid:
    return OccupancyGrid.from_boxes(
        [
            Box2D(2.0, -0.05, 2.1, 0.05),
            Box2D(2.0, 3.05, 2.1, 0.05),
            Box2D(-0.05, 1.5, 0.05, 1.6),
            Box2D(4.05, 1.5, 0.05, 1.6),
            Box2D(1.2, 1.8, 0.2, 0.3),
        ],
        [-0.3, -0.3, 4.3, 3.3],
        0.05,
    )


def cast(grid: OccupancyGrid, p: Pose2D, angles: np.ndarray) -> np.ndarray:
    out = np.full(angles.shape, np.inf)
    for i, a in enumerate(angles):
        th = p.yaw_rad + a
        for r in np.arange(0.05, 6.0, 0.01):
            if not grid.is_free(p.x_m + r * math.cos(th), p.y_m + r * math.sin(th)):
                out[i] = r
                break
    return out


class BresenhamTest(unittest.TestCase):
    def test_line(self) -> None:
        xs, ys = bresenham(0, 0, 5, 2)
        self.assertEqual(xs[0], 0)
        self.assertEqual(len(xs), 5)
        self.assertTrue(np.all(np.diff(xs) >= 0))


class GridMapperTest(unittest.TestCase):
    def test_builds_room_with_odometry_drift(self) -> None:
        truth = room()
        angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
        path = [Pose2D(0.6 + 0.12 * k, 0.6 + 0.05 * k, 0.1 * k) for k in range(20)]
        # 里程计：每步额外 +1 cm x 漂移 + 0.5° 偏航漂移
        odom = [
            Pose2D(p.x_m + 0.01 * k, p.y_m, p.yaw_rad + math.radians(0.5) * k)
            for k, p in enumerate(path)
        ]
        m = GridMapper(
            MapperConfig(
                bounds_xy_m=(-0.5, -0.5, 4.5, 3.5),
                resolution_m=0.05,
                update_distance_m=0.05,
                update_angle_rad=0.05,
                match_min_scans=2,
            ),
            initial_pose=path[0],
        )
        for p, o in zip(path, odom, strict=True):
            m.update(o, angles, cast(truth, p, angles))
        end_err = math.hypot(m.pose.x_m - path[-1].x_m, m.pose.y_m - path[-1].y_m)
        odom_err = math.hypot(odom[-1].x_m - path[-1].x_m, odom[-1].y_m - path[-1].y_m)
        self.assertGreater(m.corrections, 5)
        self.assertLess(end_err, odom_err)
        g = m.to_grid()
        # 墙应被建出来：地图中 (2.0, 3.0) 附近占据、房间中部 (3.0, 1.0) 空闲
        self.assertFalse(g.is_free(2.0, 3.02))
        self.assertTrue(g.is_free(3.0, 1.0))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m.yaml"
            saved = m.save(str(p))
            back = OccupancyGrid.from_pgm(p)
            np.testing.assert_array_equal(saved.grid, back.grid)


class ExtrinsicsTest(unittest.TestCase):
    def test_pose_matrix_and_file_roundtrip(self) -> None:
        from emb_apps.platform import load_extrinsics, pose_to_matrix, save_extrinsics

        T = pose_to_matrix([0.1, 0.2, 0.3], [0.1, -0.2, 0.3])
        R = T[:3, :3]
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ext.yaml"
            save_extrinsics(p, {"left": T, "head_cam": np.eye(4)}, {"method": "test"})
            back = load_extrinsics(p)
            np.testing.assert_allclose(back["left"], T, atol=1e-6)

    def test_example_file_is_valid(self) -> None:
        from emb_apps.platform import load_extrinsics

        root = Path(__file__).resolve().parents[3]
        ext = load_extrinsics(
            root / "configs" / "calib" / "wheeled_humanoid_extrinsics.example.yaml"
        )
        self.assertEqual(sorted(ext), ["head_cam", "left", "right"])
        # 相机光学 z 轴（前）应朝前下方
        z = ext["head_cam"][:3, 2]
        self.assertGreater(z[0], 0.5)
        self.assertLess(z[2], 0.0)

    def test_rigid_fit_and_limits(self) -> None:
        import sys

        root = Path(__file__).resolve().parents[3]
        sys.path.insert(0, str(root / "tools"))
        from calibrate_robot import limits_from_samples, rigid_fit
        from emb_apps.platform import pose_to_matrix

        T = pose_to_matrix([0.1, 0.16, 0.84], [0.0, 0.05, 0.02])
        rng = np.random.default_rng(0)
        src = rng.uniform(-0.3, 0.3, size=(12, 3))
        dst = src @ T[:3, :3].T + T[:3, 3] + rng.normal(0, 0.001, size=src.shape)
        est, rms = rigid_fit(src, dst)
        np.testing.assert_allclose(est[:3, 3], T[:3, 3], atol=0.003)
        self.assertLess(rms, 0.003)
        lo, hi = limits_from_samples(np.array([[-1.0, 0.0], [1.0, 2.0], [0.0, 1.0]]), 0.05)
        self.assertEqual((lo, hi), ([-0.95, 0.05], [0.95, 1.95]))


if __name__ == "__main__":
    unittest.main()
