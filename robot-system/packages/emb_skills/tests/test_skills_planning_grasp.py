"""碰撞感知规划 + 抓取候选 + 可动部件（差距 §2）。纯计算，不依赖仿真。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from emb_core.collision import ArmCollisionModel, CollisionWorld
from emb_core.errors import PlanningError
from emb_core.geometry import Transform
from emb_core.kinematics import KinematicChain, RevoluteJoint
from emb_skills.arm_planner import ArmMotionPlanner, MotionPlanConfig, time_parameterize
from emb_skills.articulated import Articulated, StallDetector, approach_points, open_path
from emb_skills.grasp_planner import GraspConfig, GraspMemory, generate, score


def v(*x: float) -> np.ndarray:
    return np.array(x, dtype=float)


def planar_arm() -> KinematicChain:
    j1 = RevoluteJoint("j1", Transform.identity(), v(0, 0, 1))
    j2 = RevoluteJoint("j2", Transform(np.eye(3), v(0.2, 0, 0)), v(0, 0, 1))
    return KinematicChain("planar", (j1, j2), Transform(np.eye(3), v(0.2, 0, 0)))


class MotionPlannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = ArmCollisionModel(planar_arm(), radii_m=[0.02, 0.02, 0.02], skip_first=0)
        self.planner = ArmMotionPlanner(
            self.model,
            v(-math.pi, -2.5),
            v(math.pi, 2.5),
            MotionPlanConfig(max_iterations=4000, seed=1),
        )

    def test_direct_when_free(self) -> None:
        plan = self.planner.plan(v(0, 0), v(1.0, 0.5), CollisionWorld())
        self.assertTrue(plan.direct)
        np.testing.assert_allclose(plan.trajectory[-1], [1.0, 0.5], atol=1e-9)

    def test_detours_around_obstacle(self) -> None:
        # 手臂从 -60° 转到 +60°；+x 方向 0.25 ~ 0.4 m 处有一根柱子，直接转过去整条臂会扫到它
        w = CollisionWorld(margin_m=0.01)
        w.add_box([0.33, 0.0, 0.0], [0.03, 0.03, 0.2], "post")
        a, b = v(-math.radians(60), 0.0), v(math.radians(60), 0.0)
        cc_direct = all(
            not w.in_collision(self.model.capsules(a + (b - a) * k / 40)) for k in range(41)
        )
        self.assertFalse(cc_direct)
        plan = self.planner.plan(a, b, w)
        self.assertFalse(plan.direct)
        for q in plan.trajectory:
            # 路点按 0.03 rad 分辨率校验过 ≥ margin；插值点之间允许略低于余量，但不能真正穿透
            self.assertGreater(w.clearance(self.model.capsules(q)), 0.0, q)
        np.testing.assert_allclose(plan.trajectory[-1], b, atol=1e-9)
        # 同一问题两次规划结果相同（确定性，便于复现）
        again = self.planner.plan(a, b, w)
        np.testing.assert_allclose(again.trajectory, plan.trajectory)

    def test_start_or_goal_in_collision(self) -> None:
        w = CollisionWorld()
        w.add_box([0.3, 0.0, 0.0], [0.05, 0.05, 0.2], "post")
        with self.assertRaises(PlanningError):
            self.planner.plan(v(0, 0), v(1.5, 0), w)
        with self.assertRaises(PlanningError):
            self.planner.plan(v(1.5, 0), v(0, 0), w)

    def test_extra_dims_kept_and_timing(self) -> None:
        plan = self.planner.plan(v(0, 0, 0.7), v(0.5, 0.2, 0.0), CollisionWorld())
        self.assertEqual(plan.trajectory.shape[1], 3)
        self.assertTrue(np.all(plan.trajectory[:, 2] == 0.7))  # 夹爪维保持起点值
        traj = time_parameterize([v(0.0), v(1.0)], max_rad_s=1.0, dt_s=0.1)
        peak = float(np.max(np.abs(np.diff(traj[:, 0])))) / 0.1
        self.assertLessEqual(peak, 1.0 + 1e-6)


class GraspTest(unittest.TestCase):
    def test_top_and_side_candidates(self) -> None:
        box = generate(v(0.3, 0.0, 0.765), (0.03, 0.03, 0.03), 0.75, (0.0, 0.0))
        self.assertEqual({g.kind for g in box}, {"top"})
        tall = generate(v(0.3, 0.0, 0.785), (0.04, 0.03, 0.07), 0.75, (0.0, 0.0))
        self.assertIn("side", {g.kind for g in tall})
        side = next(g for g in tall if g.kind == "side")
        np.testing.assert_allclose(side.approach[:2], [1.0, 0.0], atol=1e-9)  # 从机器人方向接近
        for g in tall:
            self.assertGreaterEqual(g.position[2], 0.75 + GraspConfig().table_clearance_m - 1e-9)

    def test_filters_and_ranking(self) -> None:
        # 长方体 10 cm × 3 cm：夹长边（开度 10 cm）超过夹爪最大开度 → 被过滤；夹短边的排最前
        cands = generate(v(0.3, 0.0, 0.765), (0.10, 0.03, 0.03), 0.75, (0.0, 0.0), yaw_obj_rad=0.0)
        ranked = score(cands, "box")
        self.assertTrue(ranked)
        self.assertTrue(all(g.opening_m <= GraspConfig().max_opening_m for g in ranked))
        self.assertAlmostEqual(ranked[0].opening_m, 0.03, delta=0.005)
        # 不可达 / 碰撞的被过滤
        self.assertEqual(score(cands, "box", reach=lambda g: None), [])
        self.assertEqual(score(cands, "box", clearance=lambda g: -0.01), [])

    def test_history_changes_choice(self) -> None:
        cands = generate(v(0.3, 0.0, 0.785), (0.035, 0.035, 0.07), 0.75, (0.0, 0.0))
        mem = GraspMemory()
        first = score(cands, "cup", memory=mem)[0]
        for _ in range(6):
            mem.report("cup", first.key, False)
        for g in cands:
            if g.kind == "side":
                for _ in range(6):
                    mem.report("cup", g.key, True)
                break
        self.assertEqual(score(cands, "cup", memory=mem)[0].kind, "side")
        self.assertAlmostEqual(mem.rate("cup", first.key), 1 / 8)


class ArticulatedTest(unittest.TestCase):
    def test_drawer_path(self) -> None:
        d = Articulated("drawer1", "drawer", v(0.5, 0.0, 0.6), v(-1, 0, 0), max_open=0.25)
        path = open_path(d, 0.2)
        np.testing.assert_allclose(path[0], [0.5, 0, 0.6])
        np.testing.assert_allclose(path[-1], [0.3, 0, 0.6])
        self.assertLessEqual(
            max(np.linalg.norm(b - a) for a, b in zip(path, path[1:], strict=False)), 0.02 + 1e-9
        )
        pre, h = approach_points(d)
        np.testing.assert_allclose(pre, [0.44, 0, 0.6])
        self.assertEqual(len(open_path(d, 1.0)), len(open_path(d, 0.25)))  # 超出最大开度按最大算

    def test_door_arc(self) -> None:
        door = Articulated(
            "door1",
            "door",
            v(0.5, 0.4, 0.8),
            v(0, 0, 1),
            hinge_m=v(0.5, 0.0, 0.0),
            max_open=math.pi / 2,
        )
        path = open_path(door, math.pi / 2)
        for p in path:
            self.assertAlmostEqual(
                float(np.linalg.norm(p[:2] - [0.5, 0.0])), 0.4, places=9
            )  # 在圆弧上
            self.assertAlmostEqual(p[2], 0.8)
        np.testing.assert_allclose(path[-1], [0.1, 0.0, 0.8], atol=1e-9)
        with self.assertRaises(PlanningError):
            open_path(Articulated("d", "door", v(0, 0, 0), v(0, 0, 1)), 0.5)

    def test_stall_detector(self) -> None:
        s = StallDetector()
        for _ in range(4):
            self.assertFalse(s.update(v(0, 0, 0), v(0.02, 0, 0)))
        self.assertTrue(s.update(v(0, 0, 0), v(0.02, 0, 0)))
        self.assertFalse(s.update(v(0, 0, 0), v(0.001, 0, 0)))  # 恢复跟踪后清零


if __name__ == "__main__":
    unittest.main()
