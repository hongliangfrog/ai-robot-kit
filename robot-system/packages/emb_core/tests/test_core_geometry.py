from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.errors import ValidationError
from emb_core.geometry import (
    Transform,
    axis_angle_to_matrix,
    matrix_to_quat,
    matrix_to_rpy,
    quat_to_matrix,
    rotation_angle_rad,
    rpy_to_matrix,
    so3_log,
)
from emb_core.kinematics import KinematicChain


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return quat_to_matrix(q)


class TestRotations(unittest.TestCase):
    def test_quat_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(50):
            r = random_rotation(rng)
            np.testing.assert_allclose(quat_to_matrix(matrix_to_quat(r)), r, atol=1e-12)
            self.assertGreaterEqual(matrix_to_quat(r)[3], 0.0)

    def test_rpy_roundtrip(self) -> None:
        rng = np.random.default_rng(1)
        for _ in range(50):
            rpy = rng.uniform([-3, -1.5, -3], [3, 1.5, 3])
            r = rpy_to_matrix(*rpy)
            np.testing.assert_allclose(rpy_to_matrix(*matrix_to_rpy(r)), r, atol=1e-9)

    def test_so3_log_matches_axis_angle(self) -> None:
        axis = np.array([0.3, -0.5, 0.8])
        axis /= np.linalg.norm(axis)
        for angle in (1e-10, 0.3, 2.0, math.pi - 1e-7, math.pi):
            r = axis_angle_to_matrix(axis, angle)
            w = so3_log(r)
            self.assertAlmostEqual(float(np.linalg.norm(w)), angle, places=5)
            np.testing.assert_allclose(
                axis_angle_to_matrix(w, np.linalg.norm(w)) if angle > 1e-6 else np.eye(3),
                r,
                atol=1e-5,
            )

    def test_rotation_angle(self) -> None:
        self.assertAlmostEqual(rotation_angle_rad(rpy_to_matrix(0, 0, 0.5)), 0.5)


class TestTransform(unittest.TestCase):
    def test_inverse_and_compose(self) -> None:
        rng = np.random.default_rng(2)
        a = Transform(random_rotation(rng), rng.normal(size=3))
        b = Transform(random_rotation(rng), rng.normal(size=3))
        np.testing.assert_allclose((a @ a.inverse()).matrix(), np.eye(4), atol=1e-12)
        np.testing.assert_allclose((a @ b).matrix(), a.matrix() @ b.matrix(), atol=1e-12)

    def test_apply_batch(self) -> None:
        t = Transform.from_xyz_rpy([1, 2, 3], [0, 0, math.pi / 2])
        pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        np.testing.assert_allclose(t.apply(pts), [[1, 3, 3], [0, 2, 3]], atol=1e-12)
        np.testing.assert_allclose(t.apply(pts[0]), [1, 3, 3], atol=1e-12)

    def test_invalid_rotation(self) -> None:
        with self.assertRaises(ValidationError):
            Transform(np.diag([1.0, 1.0, -1.0]), np.zeros(3))


class TestKinematics(unittest.TestCase):
    def chain(self) -> KinematicChain:
        return KinematicChain.from_dict(
            {
                "name": "planar2",
                "joints": [
                    {"name": "j1", "xyz_m": [0, 0, 0], "axis": [0, 0, 1]},
                    {"name": "j2", "xyz_m": [0.5, 0, 0], "axis": [0, 0, 1]},
                ],
                "tool": {"xyz_m": [0.3, 0, 0]},
            }
        )

    def test_planar_two_link(self) -> None:
        chain = self.chain()
        for q1, q2 in [(0.0, 0.0), (0.4, -0.9), (1.2, 0.5)]:
            expected = [
                0.5 * math.cos(q1) + 0.3 * math.cos(q1 + q2),
                0.5 * math.sin(q1) + 0.3 * math.sin(q1 + q2),
                0.0,
            ]
            np.testing.assert_allclose(chain.tcp_position_m([q1, q2]), expected, atol=1e-12)

    def test_dimension_checked(self) -> None:
        with self.assertRaises(ValidationError):
            self.chain().forward([0.0])


if __name__ == "__main__":
    unittest.main()
