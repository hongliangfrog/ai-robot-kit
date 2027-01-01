"""移动操作技能的规划部分（不依赖 MuJoCo）：选臂、笛卡尔轨迹、夹爪保持、轨迹播放。"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from emb_core.errors import PlanningError
from emb_core.gripper import GripperSpec
from emb_core.kinematics import KinematicChain
from emb_core.types import JointState, Observation
from emb_skills.manipulation import ArmModel, ArmMotionPolicy, ArmPlanner, ManipulationSkills

ROOT = Path(__file__).resolve().parents[3]
CHAIN = KinematicChain.from_yaml(ROOT / "configs" / "robot" / "chains" / "sim_so101.yaml")
LO = np.array([-2.0, -1.8, -1.6, -1.8, -2.8, 0.0])
HI = np.array([2.0, 1.8, 1.6, 1.8, 2.8, 1.2])
STOW = np.array([0.0, -1.75, 1.55, 1.75, 0.0, 1.0])
MODEL = ArmModel(CHAIN, GripperSpec("gripper", 1.0, 0.0), LO, HI, STOW)


class ArmPlannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pl = ArmPlanner(MODEL, 1.0 / 30.0, max_speed_m_s=0.15)

    def test_cartesian_is_straight_and_reaches(self) -> None:
        q0 = self.pl.reach_seed(STOW, np.array([0.22, 0.0, 0.0]))
        rows = self.pl.cartesian(q0, np.array([0.22, 0.0, -0.10]))
        tcp = np.array([CHAIN.tcp_position_m(r[:5]) for r in rows])
        np.testing.assert_allclose(tcp[-1], [0.22, 0.0, -0.10], atol=2e-4)
        # 直线：x、y 基本不变
        self.assertLess(float(np.max(np.abs(tcp[:, 0] - 0.22))), 2e-3)
        self.assertLess(float(np.max(np.abs(tcp[:, 1]))), 2e-3)
        # 平滑：相邻步关节变化小
        self.assertLess(float(np.max(np.abs(np.diff(rows, axis=0)))), 0.08)
        # 限位内
        self.assertTrue(np.all(rows >= LO - 1e-9) and np.all(rows <= HI + 1e-9))

    def test_unreachable(self) -> None:
        with self.assertRaises(PlanningError):
            self.pl.reach_seed(STOW, np.array([0.8, 0.0, 0.0]))

    def test_gripper_segment(self) -> None:
        rows = self.pl.gripper(STOW, 0.0)
        self.assertAlmostEqual(float(rows[-1, 5]), 0.0)
        self.assertTrue(np.all(np.diff(rows[:, 5]) <= 1e-12))
        np.testing.assert_array_equal(rows[:, :5], np.tile(STOW[:5], (len(rows), 1)))


class _Arm:
    def __init__(self, name: str) -> None:
        self.name = name
        self.joint_names = (
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        )


class _Robot:
    def __init__(self) -> None:
        self.arms = {"left": _Arm("left"), "right": _Arm("right")}
        self.cameras: dict[str, object] = {}
        self.base = None

    def read_observation(self) -> Observation:
        js = JointState(names=self.arms["left"].joint_names, position_rad=STOW.copy(), stamp_s=0.0)
        return Observation(0.0, {"left": js, "right": js})


def _T(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


class ManipulationSkillsTest(unittest.TestCase):
    def setUp(self) -> None:
        # 机器人在原点面朝 +X，左臂 y=+0.18，右臂 y=-0.18
        frames = {"left": _T(0.2, 0.18, 0.88, 0.0), "right": _T(0.2, -0.18, 0.88, 0.0)}
        self.m = ManipulationSkills(
            _Robot(),
            {},
            None,
            None,
            {"left": MODEL, "right": MODEL},  # type: ignore[arg-type]
            frames.__getitem__,
            lambda _l: None,
            {},
        )

    def test_choose_nearest_free_arm(self) -> None:
        self.assertEqual(self.m.choose_arm(np.array([0.45, 0.20, 0.76])), "left")
        self.assertEqual(self.m.choose_arm(np.array([0.45, -0.25, 0.76])), "right")
        self.m.holding["left"] = "cube"
        self.assertEqual(self.m.choose_arm(np.array([0.45, 0.20, 0.76])), "right")
        self.m.holding["right"] = "cup"
        with self.assertRaises(PlanningError):
            self.m.choose_arm(np.array([0.45, 0.20, 0.76]))

    def test_hold_target_keeps_gripper_closed(self) -> None:
        q = STOW.copy()
        q[5] = 0.55  # 夹着物体时的实测开合
        self.assertAlmostEqual(float(self.m._hold_target("left", q)[5]), 0.55)
        self.m.holding["left"] = "cube"
        self.assertAlmostEqual(float(self.m._hold_target("left", q)[5]), 0.0)

    def test_pick_not_found(self) -> None:
        r = self.m.pick("cube")
        self.assertFalse(r.ok)
        self.assertIn("not_found", r.reason)

    def test_place_requires_holding(self) -> None:
        self.assertEqual(self.m.place("bowl").reason, "not_holding")


class ArmMotionPolicyTest(unittest.TestCase):
    def test_plays_and_holds_last(self) -> None:
        robot = _Robot()
        plans = {"left": np.arange(6 * 5, dtype=float).reshape(5, 6), "right": STOW[None, :]}
        pol = ArmMotionPolicy(robot, plans, dt_s=0.1, horizon=3)  # type: ignore[arg-type]
        self.assertEqual(len(pol.spec.action_names), 12)
        obs = robot.read_observation()
        c0 = pol.act(obs)
        np.testing.assert_array_equal(c0.positions_rad[0, :6], plans["left"][0])
        np.testing.assert_array_equal(c0.positions_rad[:, 6:], np.tile(STOW, (3, 1)))
        late = Observation(1.0, obs.joints)
        c1 = pol.act(late)
        np.testing.assert_array_equal(c1.positions_rad[0, :6], plans["left"][-1])
        self.assertAlmostEqual(pol.duration_s, 0.5)


if __name__ == "__main__":
    unittest.main()
