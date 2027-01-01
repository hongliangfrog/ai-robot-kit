"""产品待办 P1 / P2：手臂碰撞检测、工作区人员入侵降速。"""

from __future__ import annotations

import unittest

import numpy as np

from emb_core.interfaces import SafetyLevel
from emb_core.types import JointCommand, JointState


def _cmd(q: list[float], t: float = 0.0) -> JointCommand:
    return JointCommand(np.asarray(q, float), stamp_s=t)


def _state(q: list[float], e: list[float] | None, t: float = 0.0) -> JointState:
    return JointState(
        ("a", "b", "g"),
        np.asarray(q, float),
        effort_nm=None if e is None else np.asarray(e, float),
        stamp_s=t,
    )


class CollisionDetectorTest(unittest.TestCase):
    def test_effort_jump_triggers_but_slow_drift_does_not(self) -> None:
        from emb_safety.collision_detect import CollisionDetector

        d = CollisionDetector([0.5, 0.5, 0.5], 1 / 30, ignore_joints=[2], warmup_steps=3)
        e = 0.0
        for k in range(100):  # 负载慢慢增加（拿起东西）：基线跟上，不报
            e += 0.005
            r = d.filter(_cmd([0, 0, 0], k), _state([0, 0, 0], [e, 0, 0], k))
            self.assertIs(r.level, SafetyLevel.OK)
        r = d.filter(_cmd([0, 0, 0]), _state([0, 0, 0], [e + 1.0, 0, 0]))  # 突然撞上
        self.assertIs(r.level, SafetyLevel.ESTOP)
        self.assertIn("collision:effort:0", r.reasons)
        # 夹爪关节（忽略）顶住物体不报
        d2 = CollisionDetector([0.5, 0.5, 0.5], 1 / 30, ignore_joints=[2], warmup_steps=0)
        d2.filter(_cmd([0, 0, 0]), _state([0, 0, 0], [0, 0, 0]))
        self.assertIs(
            d2.filter(_cmd([0, 0, 0]), _state([0, 0, 0], [0, 0, 3.0])).level, SafetyLevel.OK
        )

    def test_tracking_error_jump_without_effort(self) -> None:
        from emb_safety.collision_detect import CollisionDetector

        d = CollisionDetector(
            [1, 1, 1], 1 / 30, track_err_rad=0.2, track_jump_rad=0.05, warmup_steps=0
        )
        self.assertIs(d.filter(_cmd([0.1, 0, 0]), _state([0, 0, 0], None)).level, SafetyLevel.OK)
        self.assertIs(d.filter(_cmd([0.3, 0, 0]), _state([0, 0, 0], None)).level, SafetyLevel.ESTOP)

    def test_config_section(self) -> None:
        from emb_safety.config import build_chain, resolve_config

        cfg = {
            "schema_version": 1,
            "collision": {"effort_jump_nm": [0.5, 0.5, 0.5], "ignore_joints": [2]},
        }
        ch = build_chain(cfg, 1 / 30)
        self.assertEqual(ch.filters[0].name, "collision")
        self.assertNotIn("collision", resolve_config(cfg, None))

    def test_speed_scale_sources_take_minimum(self) -> None:
        from emb_safety.config import build_chain

        ch = build_chain(
            {"schema_version": 1, "velocity_limits": {"max_rad_s": [3.0, 3.0, 3.0]}}, 0.1
        )
        ch.set_speed_scale(0.5, source="canary")
        ch.set_speed_scale(0.2, source="arm_zone")
        self.assertAlmostEqual(ch.speed_scale, 0.2)
        ch.set_speed_scale(1.0, source="arm_zone")  # 人走开：回到灰度的 0.5，而不是 1.0
        self.assertAlmostEqual(ch.speed_scale, 0.5)
        ch.set_speed_scale(1.0, source="canary")
        self.assertAlmostEqual(ch.speed_scale, 1.0)

    def test_runtime_speed_scale_only_tightens(self) -> None:
        from emb_safety.config import build_chain

        ch = build_chain(
            {"schema_version": 1, "velocity_limits": {"max_rad_s": [3.0, 3.0, 3.0]}}, 0.1
        )
        ch.set_speed_scale(0.5)
        self.assertAlmostEqual(ch.speed_scale, 0.5)
        r = ch.filter(_cmd([1.0, 0, 0]), _state([0, 0, 0], None))
        self.assertAlmostEqual(float(r.command.position_rad[0]), 0.15)
        ch.set_speed_scale(5.0)  # 不能放宽
        self.assertAlmostEqual(ch.speed_scale, 1.0)


class ArmZoneTest(unittest.TestCase):
    def test_hand_in_workspace_slows_and_stops(self) -> None:
        from emb_safety.arm_zone import ArmZoneConfig, ArmZoneMonitor

        scales: list[float] = []
        m = ArmZoneMonitor(ArmZoneConfig(min_points=10), apply_scale=scales.append)
        rng = np.random.default_rng(0)
        tcp = [[0.3, 0.0, 0.9]]
        shoulder = [[0.1, 0.0]]
        far = rng.normal([2.0, 2.0, 1.0], 0.02, (50, 3))
        self.assertEqual(m.update(far, shoulder, tcp).scale, 1.0)
        hand_mid = rng.normal([0.3, 0.25, 0.9], 0.01, (50, 3))  # 离 TCP ≈ 0.25 m
        v = m.update(hand_mid, shoulder, tcp)
        self.assertTrue(0.2 < v.scale < 1.0)
        hand_near = rng.normal([0.3, 0.05, 0.9], 0.01, (50, 3))
        self.assertEqual(m.update(hand_near, shoulder, tcp).scale, 0.0)
        self.assertGreater(scales[-1], 0.0)  # 施加的倍率 > 0（安全链下限）
        # 桌面（已知物体盒）不算入侵
        table = rng.normal([0.3, 0.05, 0.9], 0.01, (50, 3))
        v = m.evaluate(table, shoulder, tcp, known_boxes=[([0.2, -0.1, 0.8], [0.4, 0.2, 1.0])])
        self.assertEqual(v.scale, 1.0)


if __name__ == "__main__":
    unittest.main()
