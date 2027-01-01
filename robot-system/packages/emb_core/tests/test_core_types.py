from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.errors import ValidationError
from emb_core.types import (
    ActionChunk,
    CameraFrame,
    JointCommand,
    JointState,
    Observation,
    Pose2D,
    qualified_joint_names,
    wrap_angle_rad,
)


class TestJointState(unittest.TestCase):
    def test_arrays_are_read_only_copies(self) -> None:
        src = np.array([0.1, 0.2])
        state = JointState(names=("a", "b"), position_rad=src)
        src[0] = 9.0
        self.assertEqual(state.position_rad[0], 0.1)
        with self.assertRaises(ValueError):
            state.position_rad[0] = 1.0

    def test_name_count_must_match(self) -> None:
        with self.assertRaises(ValidationError):
            JointState(names=("a",), position_rad=[0.0, 0.0])

    def test_duplicate_names_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            JointState(names=("a", "a"), position_rad=[0.0, 0.0])

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            JointState(names=("a",), position_rad=[math.nan])

    def test_optional_vectors_checked(self) -> None:
        with self.assertRaises(ValidationError):
            JointState(names=("a", "b"), position_rad=[0, 0], velocity_rad_s=[0.0])


class TestJointCommand(unittest.TestCase):
    def test_defaults(self) -> None:
        cmd = JointCommand(position_rad=[1, 2, 3])
        self.assertEqual(cmd.num_joints, 3)
        self.assertFalse(cmd.hold)
        self.assertIsNone(cmd.velocity_rad_s)


class TestCameraFrame(unittest.TestCase):
    def test_shape_checked(self) -> None:
        with self.assertRaises(ValidationError):
            CameraFrame(color=np.zeros((4, 4), dtype=np.uint8), stamp_s=0.0)

    def test_depth_shape_must_match(self) -> None:
        with self.assertRaises(ValidationError):
            CameraFrame(
                color=np.zeros((4, 4, 3), dtype=np.uint8),
                stamp_s=0.0,
                depth_m=np.zeros((3, 4), dtype=np.float32),
            )


class TestActionChunk(unittest.TestCase):
    def test_1d_promoted_to_single_step(self) -> None:
        chunk = ActionChunk(stamp_s=1.0, dt_s=0.1, positions_rad=[0.0, 1.0], names=("a", "b"))
        self.assertEqual(chunk.horizon, 1)
        self.assertEqual(chunk.dim, 2)
        self.assertAlmostEqual(chunk.end_s, 1.0)

    def test_end_time(self) -> None:
        chunk = ActionChunk(stamp_s=1.0, dt_s=0.1, positions_rad=np.zeros((5, 2)), names=("a", "b"))
        self.assertAlmostEqual(chunk.end_s, 1.4)

    def test_invalid_dt(self) -> None:
        with self.assertRaises(ValidationError):
            ActionChunk(stamp_s=0.0, dt_s=0.0, positions_rad=np.zeros((2, 1)), names=("a",))


class TestObservation(unittest.TestCase):
    def test_features_frozen_and_extended(self) -> None:
        obs = Observation(stamp_s=0.0, features={"goal": [1.0, 2.0]})
        obs2 = obs.with_features(extra=[3.0])
        self.assertEqual(set(obs.features), {"goal"})
        self.assertEqual(set(obs2.features), {"goal", "extra"})
        with self.assertRaises(TypeError):
            obs.features["x"] = np.zeros(1)  # type: ignore[index]

    def test_missing_arm(self) -> None:
        with self.assertRaises(ValidationError):
            Observation(stamp_s=0.0).joint("main")


class TestPose2D(unittest.TestCase):
    def test_wrap(self) -> None:
        self.assertAlmostEqual(wrap_angle_rad(3 * math.pi), -math.pi)
        self.assertAlmostEqual(Pose2D(0, 0, 2 * math.pi + 0.1).yaw_rad, 0.1)

    def test_compose_inverse_is_identity(self) -> None:
        p = Pose2D(1.0, -2.0, 0.7)
        q = p.compose(p.inverse())
        self.assertAlmostEqual(q.x_m, 0.0)
        self.assertAlmostEqual(q.y_m, 0.0)
        self.assertAlmostEqual(q.yaw_rad, 0.0)


class TestNames(unittest.TestCase):
    def test_qualified(self) -> None:
        self.assertEqual(qualified_joint_names("main", ["a", "b"]), ("main/a", "main/b"))


if __name__ == "__main__":
    unittest.main()
