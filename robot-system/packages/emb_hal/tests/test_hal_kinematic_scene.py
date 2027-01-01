from __future__ import annotations

import unittest

import numpy as np

from emb_core.clock import SimClock
from emb_core.gripper import GripperSpec
from emb_core.interfaces import Arm, SimScene
from emb_core.kinematics import KinematicChain
from emb_core.testing.contracts import ArmContract
from emb_hal.kinematic_scene import KinematicScene, KinematicSceneArm

CHAIN = {
    "name": "planar",
    "joints": [
        {"name": "a", "xyz_m": [0, 0, 0.1], "axis": [0, 0, 1]},
        {"name": "b", "xyz_m": [0, 0, 0], "axis": [0, 1, 0]},
    ],
    "tool": {"xyz_m": [0.2, 0, 0]},
}


def make(objects: dict | None = None, clock: SimClock | None = None) -> KinematicSceneArm:  # type: ignore[type-arg]
    scene = KinematicScene(
        KinematicChain.from_dict(CHAIN),
        GripperSpec("g", open_rad=1.0, closed_rad=0.0),
        objects or {"cube": [0.2, 0.0, 0.1], "bowl": [0.0, 0.2]},
        grasp_radius_m=0.02,
        spawn_jitter_m=0.05,
    )
    return KinematicSceneArm(
        scene=scene,
        joint_names=["a", "b", "g"],
        initial_position_rad=[0, 0, 1.0],
        clock=clock or SimClock(),
    )


class TestKinematicSceneArmContract(ArmContract, unittest.TestCase):
    def make_arm(self) -> Arm:
        return make()


class TestKinematicScene(unittest.TestCase):
    def test_protocol(self) -> None:
        self.assertIsInstance(make().scene, SimScene)

    def test_attach_follow_release(self) -> None:
        arm = make()
        scene = arm.scene
        arm.connect()
        arm.set_position([0.0, 0.0, 0.0])  # TCP 在 (0.2, 0, 0.1)，与方块重合，夹爪闭合
        self.assertEqual(scene.attached, "cube")
        arm.set_position([np.pi / 2, 0.0, 0.0])  # 转 90°，方块跟随到 (0, 0.2, 0.1)
        np.testing.assert_allclose(scene.object_pose("cube")[:3, 3], [0.0, 0.2, 0.1], atol=1e-9)
        arm.set_position([np.pi / 2, 0.0, 1.0])  # 张开：落在碗上
        self.assertIsNone(scene.attached)
        self.assertAlmostEqual(
            float(scene.object_pose("cube")[2, 3]), scene.object_pose("bowl")[2, 3] + 0.02
        )

    def test_open_gripper_does_not_grasp(self) -> None:
        arm = make()
        arm.connect()
        arm.set_position([0.0, 0.0, 1.0])
        self.assertIsNone(arm.scene.attached)

    def test_reset_jitter_deterministic(self) -> None:
        arm = make()
        s = arm.scene
        s.reset(3)
        a = s.object_pose("cube").copy()
        s.reset(3)
        np.testing.assert_allclose(s.object_pose("cube"), a)
        s.reset(None)
        np.testing.assert_allclose(s.object_pose("cube")[:3, 3], [0.2, 0.0, 0.1])


if __name__ == "__main__":
    unittest.main()
