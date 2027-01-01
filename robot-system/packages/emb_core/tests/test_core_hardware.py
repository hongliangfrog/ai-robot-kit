"""迭代 v41 ~ v50：单一参数化硬件描述与各生成物的一致性。"""

from __future__ import annotations

import copy
import math
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "configs" / "hardware" / "wheeled_humanoid.yaml"
MJCF = ROOT / "assets" / "robots" / "wheeled_humanoid" / "wheeled_humanoid.xml"


def _spec():  # type: ignore[no-untyped-def]
    from emb_core.hardware import HardwareSpec

    return HardwareSpec.load(SPEC)


class HardwareSpecTest(unittest.TestCase):
    def test_load_and_summary(self) -> None:
        s = _spec()
        self.assertEqual(s.name, "wheeled_humanoid")
        self.assertEqual(
            s.arm_joint_names,
            ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"),
        )
        sm = s.summary()
        self.assertGreater(sm["total_mass_kg"], 30)
        self.assertLess(sm["top_z_m"], s.raw["limits"]["total_height_m"])

    def test_validation_errors(self) -> None:
        from emb_core.errors import ConfigError
        from emb_core.hardware import HardwareSpec

        base = _spec().raw
        cases = []
        d = copy.deepcopy(base)
        d["arms"]["joints"][0]["limit"] = [1.0, -1.0]
        cases.append(("lower < upper", d))
        d = copy.deepcopy(base)
        d["base"]["kind"] = "tank"
        cases.append(("kind", d))
        d = copy.deepcopy(base)
        d["arms"]["mount_y_m"] = 0.3
        cases.append(("外廓", d))
        d = copy.deepcopy(base)
        d["arms"]["stow_rad"] = [0, -3.0, 0, 0, 0]
        cases.append(("stow", d))
        d = copy.deepcopy(base)
        d["schema_version"] = 9
        cases.append(("schema", d))
        for why, dd in cases:
            with self.subTest(why), self.assertRaises(ConfigError):
                HardwareSpec.from_dict(dd)

    def test_arm_chain_matches_mjcf_tcp(self) -> None:
        """臂链正运动学（零位）与现行 MJCF 的 TCP site 位置一致：硬件描述与仿真模型没有漂移。"""
        import xml.etree.ElementTree as ET

        s = _spec()
        tree = ET.parse(MJCF).getroot()
        for side in ("left", "right"):
            ch = s.arm_chain(side, from_chassis=True)
            tcp = ch.forward(np.zeros(ch.num_joints)).translation_m
            # MJCF：沿 body 链累加 pos 到 <side>_tcp site（零位时各关节旋转为单位阵）
            path = []

            def find(el, acc, side=side, path=path):  # type: ignore[no-untyped-def]
                for c in el:
                    if c.tag == "site" and c.get("name") == f"{side}_tcp":
                        path.append(acc + np.array([float(v) for v in c.get("pos").split()]))
                    if c.tag == "body":
                        find(
                            c,
                            acc + np.array([float(v) for v in (c.get("pos") or "0 0 0").split()]),
                            side,
                            path,
                        )

            find(tree.find("worldbody"), np.zeros(3))
            with self.subTest(side):
                self.assertEqual(len(path), 1)
                np.testing.assert_allclose(tcp, path[0], atol=1e-9)

    def test_limits_match_mjcf(self) -> None:
        import xml.etree.ElementTree as ET

        s = _spec()
        joints = {j.get("name"): j for j in ET.parse(MJCF).getroot().iter("joint")}
        for side in ("left", "right"):
            for j in s.arm_joints:
                lo, hi = (float(v) for v in joints[f"{side}_{j.name}"].get("range").split())
                with self.subTest(f"{side}_{j.name}"):
                    self.assertAlmostEqual(lo, j.lower)
                    self.assertAlmostEqual(hi, j.upper)

    def test_base_model_matches_mjcf_wheels(self) -> None:
        """迭代 v55：由描述得到的底盘运动学模型，轮位置与 MJCF 的轮子几何一致；正反解互逆。"""
        import xml.etree.ElementTree as ET

        from emb_core.base_kinematics import Omni

        s = _spec()
        m = s.base_model()
        self.assertIsInstance(m, Omni)
        wheels = [
            g
            for g in ET.parse(MJCF).getroot().find("worldbody/body").findall("geom")
            if g.get("type") == "cylinder" and g.get("size", "").startswith("0.05 ")
        ]
        mj = sorted(
            (round(float(p.split()[0]), 3), round(float(p.split()[1]), 3))
            for p in (g.get("pos") for g in wheels)
        )
        mine = sorted(
            (round(m.radius * math.cos(a), 3), round(m.radius * math.sin(a), 3))
            for a in m.angles_rad
        )
        self.assertEqual(mj, mine)
        v = (0.2, -0.1, 0.5)
        np.testing.assert_allclose(m.forward(m.inverse(*v)), v, atol=1e-9)

    def test_safety_limits_inside_hardware(self) -> None:
        """迭代 v56：安全链限位必须在硬件限位以内、速度不超过舵机额定（安全配置不能比硬件更宽）。"""
        import json

        from emb_core.hardware import check_safety_config

        s = _spec()
        for name in ("sim_so101", "so101"):
            p = ROOT / "configs" / "safety" / f"{name}.json"
            if not p.is_file():
                continue
            with self.subTest(name):
                self.assertEqual(
                    check_safety_config(s, json.loads(p.read_text(encoding="utf-8"))), []
                )

    def test_safety_check_catches_violation(self) -> None:
        from emb_core.hardware import check_safety_config

        bad = {
            "joint_limits": {
                "lower_rad": [-3.0, -1.8, -1.6, -1.8, -2.8, 0.0],
                "upper_rad": [2.0, 1.8, 1.6, 1.8, 2.8, 1.2],
            },
            "velocity_limits": {"max_rad_s": [9.0, 2, 2, 2, 2, 3]},
        }
        probs = check_safety_config(_spec(), bad)
        self.assertEqual(len(probs), 2)
        self.assertIn("shoulder_pan", probs[0])

    def test_nav_speed_within_hardware(self) -> None:
        from emb_core.config import load_nav
        from emb_core.hardware import check_against_limits

        s = _spec()
        for n in ("living_room", "home_real", "home_real_full"):
            nav = load_nav(ROOT / "configs", n)
            with self.subTest(n):
                self.assertEqual(check_against_limits(s, dict(nav.get("follower") or {})), [])


if __name__ == "__main__":
    unittest.main()
