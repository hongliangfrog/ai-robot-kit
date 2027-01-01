"""迭代 v42 ~ v47：由硬件描述生成的 URDF / 质量报告 / BOM / Blender 参数。"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "configs" / "hardware" / "wheeled_humanoid.yaml"


def _spec():  # type: ignore[no-untyped-def]
    from emb_core.hardware import HardwareSpec

    return HardwareSpec.load(SPEC)


class UrdfGenTest(unittest.TestCase):
    def test_parses_and_is_tree(self) -> None:
        from emb_core.hw_gen import to_urdf
        from emb_core.urdf import UrdfModel

        m = UrdfModel.from_string(to_urdf(_spec()))
        self.assertEqual(m.root, "base_link")
        for f in (
            "laser",
            "head_cam",
            "head_cam_optical",
            "left_tcp",
            "right_tcp",
            "left_wrist_cam",
        ):
            self.assertIn(f, m.links)

    def test_arm_chain_matches_spec(self) -> None:
        """URDF 取出的臂链与 HardwareSpec.arm_chain 正运动学一致（随机 20 组关节角）。"""
        from emb_core.hw_gen import to_urdf
        from emb_core.urdf import UrdfModel

        s = _spec()
        m = UrdfModel.from_string(to_urdf(s))
        rng = np.random.default_rng(0)
        for side in ("left", "right"):
            cu = m.chain("base_link", f"{side}_tcp")
            cs = s.arm_chain(side, from_chassis=True)
            self.assertEqual(cu.joint_names, cs.joint_names)
            lo, hi = m.limits(cu.joint_names)
            for _ in range(20):
                q = rng.uniform(lo, hi)
                with self.subTest(side=side):
                    np.testing.assert_allclose(
                        cu.forward(q).translation_m, cs.forward(q).translation_m, atol=1e-6
                    )
                    np.testing.assert_allclose(
                        cu.forward(q).rotation, cs.forward(q).rotation, atol=1e-6
                    )

    def test_camera_optical_frame(self) -> None:
        """光学系 z 轴 = 相机前向（下俯 pitch_down_deg）：REP-103 约定。"""
        from emb_core.hw_gen import to_urdf
        from emb_core.urdf import UrdfModel

        s = _spec()
        T = UrdfModel.from_string(to_urdf(s)).fixed_transform("base_link", "head_cam_optical")
        z = T.rotation[:, 2]
        pitch = math.radians(float(s.raw["head"]["camera"]["pitch_down_deg"]))
        # URDF 数值保留 6 位小数（π/2 → 1.570796，误差 ~3e-7）：容差按此设定（测试原先用 1e-9，写错了）
        np.testing.assert_allclose(z, [math.cos(pitch), 0.0, -math.sin(pitch)], atol=1e-5)
        pos, _ = s.head_camera_pose()
        np.testing.assert_allclose(T.translation_m, pos, atol=1e-5)

    def test_deterministic(self) -> None:
        from emb_core.hw_gen import to_urdf

        self.assertEqual(to_urdf(_spec()), to_urdf(_spec()))


class MassBomBlenderTest(unittest.TestCase):
    def test_mass_report(self) -> None:
        from emb_core.hw_gen import mass_report, static_tip_accel_limit

        s = _spec()
        rep = mass_report(s)
        self.assertAlmostEqual(rep["total_mass_kg"], s.total_mass_kg, places=3)
        self.assertLess(abs(rep["com_m"][1]), 1e-9)  # 左右对称
        self.assertGreater(rep["tip_over_margin_m"], 0)
        a = static_tip_accel_limit(s)
        self.assertGreater(a, 0.5)  # 当前结构的静态防倾覆加速度 > 0.5 m/s²

    def test_bom_markdown(self) -> None:
        from emb_core.hw_gen import to_bom_markdown

        md = to_bom_markdown(_spec())
        self.assertIn("revision A1", md)
        self.assertIn("| shoulder_pan |", md)

    def test_blender_json(self) -> None:
        from emb_core.hw_gen import to_blender_json

        d = to_blender_json(_spec())
        json.dumps(d)
        names = {p["name"] for p in d["primitives"]}
        for n in (
            "chassis",
            "torso",
            "head",
            "lidar",
            "left_shoulder_lift",
            "right_wrist_roll",
            "left_finger_l",
        ):
            self.assertIn(n, names)
        for p in d["primitives"]:
            self.assertIn(p["material"], d["materials"])
            self.assertTrue(all(v > 0 for v in p["dimensions"]), p)


if __name__ == "__main__":
    unittest.main()
