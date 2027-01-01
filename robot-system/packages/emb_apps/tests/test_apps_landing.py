"""剩余模块落地：URDF 外参、抓取质量重排、底盘选位恢复、笛卡尔伺服遥操作。替身，不启动仿真。"""

from __future__ import annotations

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

URDF = """<robot name="r">
  <link name="base_link"/><link name="left_base"/><link name="cam"/>
  <joint name="m1" type="fixed"><parent link="base_link"/><child link="left_base"/><origin xyz="0.1 0.2 0.3"/></joint>
  <joint name="m2" type="fixed"><parent link="base_link"/><child link="cam"/><origin xyz="0 0 1" rpy="0 0 1.0"/></joint>
</robot>"""


class UrdfExtrinsicsTest(unittest.TestCase):
    def test_frames_from_urdf(self) -> None:
        from emb_apps.platform import extrinsics_from_urdf

        with TemporaryDirectory() as d:
            (Path(d) / "robot.urdf").write_text(URDF, encoding="utf-8")
            ext = extrinsics_from_urdf(
                Path(d),
                {"file": "robot.urdf", "frames": {"left": "left_base", "head_cam": "cam"}},
                ["left", "head_cam"],
            )
        self.assertTrue(np.allclose(ext["left"][:3, 3], [0.1, 0.2, 0.3]))
        self.assertAlmostEqual(math.atan2(ext["head_cam"][1, 0], ext["head_cam"][0, 0]), 1.0)


class GraspQualityRescoreTest(unittest.TestCase):
    def test_antipodal_bonus_prefers_closing_across_short_side(self) -> None:
        from emb_apps.generalist import GeneralistAgent
        from emb_skills.grasp_planner import generate, score

        # 长方体点云：长边沿 x（8 cm）、短边沿 y（3 cm）、高 4 cm，中心 (0, 0, 0.02)
        rng = np.random.default_rng(0)
        pts = []
        for _ in range(3000):
            f = rng.integers(0, 4)
            x, y, z = rng.uniform(-0.04, 0.04), rng.uniform(-0.015, 0.015), rng.uniform(0.0, 0.04)
            if f == 0:
                x = -0.04
            elif f == 1:
                x = 0.04
            elif f == 2:
                y = -0.015
            else:
                y = 0.015
            pts.append((x, y, z))
        cloud = np.asarray(pts)
        cands = score(generate(np.array([0, 0, 0.02]), (0.08, 0.03, 0.04), 0.0, (-1.0, 0.0)), "box")
        me = SimpleNamespace()
        out = GeneralistAgent._rescore_antipodal(me, cands, cloud)  # type: ignore[arg-type]
        top = [g for g in out if g.kind == "top"][0]
        self.assertAlmostEqual(abs(math.sin(top.yaw_rad)), 1.0, places=6)  # 沿 y（短边）闭合
        self.assertTrue(any("antipodal=" in r for r in top.reasons))


class BasePlacementRecoveryTest(unittest.TestCase):
    def test_tries_candidates_until_navigation_succeeds(self) -> None:
        from emb_apps.generalist import GeneralistAgent, GeneralistResult
        from emb_core.interfaces import SkillStatus
        from emb_core.kinematics import KinematicChain

        chain = KinematicChain.from_dict(
            {
                "joints": [
                    {"name": "j1", "axis": [0, 0, 1]},
                    {"name": "j2", "xyz_m": [0, 0, 0.05], "axis": [0, 1, 0]},
                    {"name": "j3", "xyz_m": [0.2, 0, 0], "axis": [0, 1, 0]},
                ],
                "tool": {"xyz_m": [0.2, 0, 0]},
            }
        )
        arm = SimpleNamespace(
            n_chain=3, chain=chain, lower_rad=-np.full(4, 2.5), upper_rad=np.full(4, 2.5)
        )
        outcomes = iter([SkillStatus.FAILED, SkillStatus.SUCCEEDED])
        goals: list[object] = []
        nav = SimpleNamespace(
            planner=SimpleNamespace(is_free=lambda x, y: True),
            go_to=lambda p: goals.append(p) or SimpleNamespace(status=next(outcomes), reason="x"),
        )
        said: list[str] = []
        agent = SimpleNamespace(
            manip=SimpleNamespace(arms={"left": arm}),
            navigator=nav,
            say=said.append,
            frames=SimpleNamespace(extrinsics={"left": np.eye(4)}),
        )
        me = SimpleNamespace(agent=agent, _reach_maps={})
        res = GeneralistResult(True, "")
        ok = GeneralistAgent._replace_base(me, "left", np.array([1.0, 0.0, 0.1]), res)  # type: ignore[arg-type]
        self.assertTrue(ok)
        self.assertEqual(len(goals), 2)  # 第一个站位失败，换下一个
        self.assertEqual([s[0] for s in res.steps], ["base_placement", "base_placement"])
        self.assertIn("left", me._reach_maps)  # 可达性地图缓存


class ServoTakeoverTest(unittest.TestCase):
    def test_arm_twist_moves_along_x(self) -> None:
        from emb_apps.takeover import TakeoverController
        from emb_core.kinematics import KinematicChain

        chain = KinematicChain.from_dict(
            {
                "joints": [
                    {"name": "j1", "axis": [0, 0, 1]},
                    {"name": "j2", "xyz_m": [0, 0, 0.05], "axis": [0, 1, 0]},
                    {"name": "j3", "xyz_m": [0.2, 0, 0], "axis": [0, 1, 0]},
                ],
                "tool": {"xyz_m": [0.2, 0, 0]},
            }
        )
        arm = SimpleNamespace(
            n_chain=3, chain=chain, lower_rad=-np.full(4, 2.5), upper_rad=np.full(4, 2.5)
        )
        q0 = np.array([0.0, -0.6, 1.2, 0.5])
        ran: list[np.ndarray] = []
        manip = SimpleNamespace(
            arms={"left": arm},
            arm_frame=lambda a: np.eye(4),
            cfg=SimpleNamespace(dt_s=0.05),
            _current=lambda: {"left": q0},
            _hold_target=lambda a, q: np.asarray(q, float),
            _run=lambda a, segs: ran.append(segs[0]) or SimpleNamespace(reason="done"),
        )
        tc = TakeoverController(SimpleNamespace(agent=SimpleNamespace(manip=manip)))
        reason, status = tc._arm_twist("left", np.array([0.05, 0.0, 0.0]), 0.2)
        self.assertEqual(reason, "done")
        traj = ran[0]
        p0 = chain.tcp_position_m(q0[:3])
        p1 = chain.tcp_position_m(traj[-1][:3])
        self.assertGreater(p1[0] - p0[0], 0.005)
        self.assertLess(abs(p1[1] - p0[1]), 1e-3)
        self.assertEqual(float(traj[-1][3]), 0.5)  # 夹爪维不变


if __name__ == "__main__":
    unittest.main()
