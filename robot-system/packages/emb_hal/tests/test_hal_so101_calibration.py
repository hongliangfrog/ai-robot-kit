"""SO-101 标定纯算法与写回（ADR-0029）：零位 / 符号、限位、硬件交集、保留注释的写回、完整性检查。"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from emb_core.errors import ConfigError
from emb_hal import so101_calibration as cal
from emb_hal.so101 import SO101Arm

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "configs" / "robot" / "wheeled_single_arm_real.yaml"
SAFETY = ROOT / "configs" / "safety" / "so101_single_arm.json"


class ZeroAndSignTest(unittest.TestCase):
    def test_recovers_signs_and_offsets_of_a_simulated_arm(self) -> None:
        rng = np.random.default_rng(0)
        true_sign = np.array([1, -1, -1, 1, -1], float)
        true_off = rng.uniform(-1.0, 1.0, 5)

        # 设备读数 v（度）与 URDF 角 q 的关系：q = sign·rad(v) + off  ⇔  v = deg((q − off)·sign)
        def reading(q: np.ndarray) -> np.ndarray:
            return np.degrees((q - true_off) * true_sign)

        v0 = reading(np.zeros(5))
        moved = v0.copy()
        for i in range(5):
            q = np.zeros(5)
            q[i] = math.radians(25)
            moved[i] = reading(q)[i]
        signs = cal.signs_from_motion(v0, moved)
        offs = cal.offsets_from_zero(v0, signs)
        np.testing.assert_array_equal(signs, true_sign)
        np.testing.assert_allclose(offs, true_off, atol=1e-5)
        # 用标定结果构造适配器：任意姿态换算回 URDF 角
        arm = SO101Arm(
            port="/dev/x",
            lower_rad=[-3] * 6,
            upper_rad=[3] * 6,
            joint_signs=signs + [1.0],
            joint_offsets_rad=offs + [0.0],
        )
        q = np.array([0.3, -0.5, 1.0, 0.2, -1.1])
        raw = np.append(reading(q), 50.0)
        np.testing.assert_allclose(arm._to_rad(raw)[:5], q, atol=1e-5)

    def test_insufficient_motion_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"关节 \[2\]"):
            cal.signs_from_motion([0, 0, 0], [30, -20, 3])


class LimitsTest(unittest.TestCase):
    def test_margin_and_hardware_intersection(self) -> None:
        s = np.array([[-1.0, -2.0], [1.0, 0.5], [0.0, 2.2]])
        lo, hi = cal.limits_from_samples(s, 0.05)
        self.assertEqual((lo, hi), ([-0.95, -1.95], [0.95, 2.15]))
        lo2, hi2, notes = cal.clamp_to_hardware(lo, hi, [-2.0, -1.85], [2.0, 1.85])
        self.assertEqual((lo2, hi2), ([-0.95, -1.85], [0.95, 1.85]))
        self.assertEqual(len(notes), 1)
        with self.assertRaises(ValueError):
            cal.limits_from_samples(np.array([[0.0, 0.0], [0.05, 1.0]]), 0.05)

    def test_effort(self) -> None:
        self.assertAlmostEqual(cal.SERVO_STALL_NM["12v"], 2.942, places=3)
        self.assertEqual(cal.effort_limits(2.942, 0.6, 2), [1.765, 1.765])
        with self.assertRaises(ValueError):
            cal.effort_limits(1.0, 1.5)


class WriteBackTest(unittest.TestCase):
    def test_set_arm_fields_keeps_comments_and_other_keys(self) -> None:
        text = REAL.read_text(encoding="utf-8")
        out = cal.set_arm_fields(
            text, "arm", {"lower_rad": [-1.0] * 6, "load_to_nm": 2.942, "new_key": True}
        )
        doc = yaml.safe_load(out)
        self.assertEqual(doc["arms"]["arm"]["lower_rad"], [-1.0] * 6)
        self.assertEqual(doc["arms"]["arm"]["load_to_nm"], 2.942)
        self.assertTrue(doc["arms"]["arm"]["new_key"])
        self.assertIn("# tools/calibrate_so101.py limits 写入", out)  # 行尾注释保留
        self.assertEqual(len(out.splitlines()), len(text.splitlines()) + 1)
        before, after = yaml.safe_load(text), doc
        for k in ("cameras", "base", "lidar", "safety"):
            self.assertEqual(before[k], after[k])
        with self.assertRaises(KeyError):
            cal.set_arm_fields(text, "left", {"x": 1})


class StatusTest(unittest.TestCase):
    def _calibrate(self, tmp: Path) -> tuple[dict, dict]:  # type: ignore[type-arg]
        """模拟完整标定流程（写回到临时副本），返回（臂配置，安全配置）。"""
        text = cal.set_arm_fields(
            REAL.read_text(encoding="utf-8"),
            "arm",
            {
                "joint_signs": [1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
                "joint_offsets_rad": [0.0, 0.1, -0.1, 0.0, 0.0, 0.0],
                "lower_rad": [-1.9, -1.7, -1.5, -1.7, -2.7, 0.0],
                "upper_rad": [1.9, 1.7, 1.5, 1.7, 2.7, 1.2],
                "load_to_nm": 2.942,
            },
        )
        sp = tmp / "s.json"
        sp.write_text(SAFETY.read_text(encoding="utf-8"), encoding="utf-8")
        cal.update_safety_json(
            sp,
            joint_limits=(
                [-1.85, -1.65, -1.45, -1.65, -2.65, 0.05],
                [1.85, 1.65, 1.45, 1.65, 2.65, 1.15],
            ),
            max_abs_nm=cal.effort_limits(2.942),
        )
        return yaml.safe_load(text)["arms"]["arm"], json.loads(sp.read_text(encoding="utf-8"))

    def test_committed_real_config_is_blocked(self) -> None:
        doc = yaml.safe_load(REAL.read_text(encoding="utf-8"))
        items = cal.calibration_status(
            "arm", doc["arms"]["arm"], json.loads(SAFETY.read_text("utf-8")), check_files=False
        )
        self.assertTrue(items and not any(i.ok for i in items))
        c = dict(doc["arms"]["arm"])
        c.pop("type")
        with self.assertRaises(ConfigError):  # 未标定：设备都构造不出来
            SO101Arm(name="arm", **c)

    def test_after_calibration_everything_passes_and_safety_loads(self) -> None:
        from emb_safety.config import load_chain

        with tempfile.TemporaryDirectory() as t:
            arm_cfg, sdoc = self._calibrate(Path(t))
            hw = ([-2.05, -1.85, -1.65, -1.85, -2.85, 0.0], [2.05, 1.85, 1.65, 1.85, 2.85, 1.2])
            items = cal.calibration_status("arm", arm_cfg, sdoc, hw, check_files=False)
            self.assertTrue(all(i.ok for i in items), [i for i in items if not i.ok])
            c = dict(arm_cfg)
            c.pop("type")
            SO101Arm(name="arm", **c)  # 零位标定齐全：可以构造
            p = Path(t) / "chain.json"
            p.write_text(json.dumps(sdoc), encoding="utf-8")
            load_chain(p, 1 / 30, ROOT / "configs")  # 安全链不再报 null
            # 安全链比设备限位宽 → 不通过
            sdoc["joint_limits"]["upper_rad"][0] = 2.0
            bad = [
                i.name
                for i in cal.calibration_status("arm", arm_cfg, sdoc, hw, check_files=False)
                if not i.ok
            ]
            self.assertEqual(bad, ["安全链限位"])
            # 设备限位超出硬件描述 → 不通过
            arm_cfg["upper_rad"][1] = 2.0
            bad = [
                i.name
                for i in cal.calibration_status("arm", arm_cfg, None, hw, check_files=False)
                if not i.ok
            ]
            self.assertEqual(bad, ["关节限位（机器人配置）"])

    def test_lerobot_calibration_path(self) -> None:
        p = cal.lerobot_calibration_path("so101_arm", "follower", "/tmp/c")
        self.assertEqual(p, Path("/tmp/c/so101_arm.json"))
        self.assertEqual(
            cal.lerobot_calibration_path("x", "leader").parts[-3:],
            ("teleoperators", "so_leader", "x.json"),
        )


if __name__ == "__main__":
    unittest.main()
