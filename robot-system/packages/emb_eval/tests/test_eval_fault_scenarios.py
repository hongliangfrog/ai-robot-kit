"""场景级故障（第三轮 v3）：注入与恢复逻辑（替身，不启动仿真）。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from emb_core.errors import HardwareError
from emb_core.types import Pose2D


def _asm(with_fault_api: bool = False):  # type: ignore[no-untyped-def]
    angles = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    nav = SimpleNamespace(scan=lambda: (angles, np.full(8, 2.0)))
    pose = {"p": Pose2D(1.0, 2.0, 0.0)}
    inner_loc = SimpleNamespace(pose2d=lambda: pose["p"])
    loc = SimpleNamespace(inner=inner_loc)
    if with_fault_api:

        class B:
            fault = ""

            def inject_fault(self, r: str) -> None:
                self.fault = r

            def reset_fault(self) -> bool:
                self.fault = ""
                return True

        base = B()
    else:
        base = SimpleNamespace(read_state=lambda: "ok", send_velocity=lambda c: None)
    hb = SimpleNamespace(link=SimpleNamespace(sent=[]))
    hb.link.heartbeat = hb.link.sent.append
    return SimpleNamespace(
        agent=SimpleNamespace(navigator=nav, localizer=loc),
        session=SimpleNamespace(robot=SimpleNamespace(base=base)),
        heartbeat=hb,
    )


class FaultScenarioTest(unittest.TestCase):
    def test_lidar_dropout_and_restore(self) -> None:
        from emb_eval.fault_scenarios import LidarDropout

        asm = _asm()
        s = LidarDropout()
        s.inject(asm)
        _, r = asm.agent.navigator.scan()
        self.assertTrue(np.all(np.isinf(r)))
        s.clear()
        _, r = asm.agent.navigator.scan()
        self.assertTrue(np.all(r == 2.0))
        self.assertFalse(s.active)

    def test_lidar_error_raises(self) -> None:
        from emb_eval.fault_scenarios import LidarDropout

        asm = _asm()
        s = LidarDropout(error=True)
        s.inject(asm)
        with self.assertRaises(HardwareError):
            asm.agent.navigator.scan()
        s.clear()
        asm.agent.navigator.scan()

    def test_base_disconnect_plain_and_latching(self) -> None:
        from emb_eval.fault_scenarios import BaseDisconnect

        asm = _asm()
        s = BaseDisconnect()
        s.inject(asm)
        with self.assertRaises(HardwareError):
            asm.session.robot.base.read_state()
        s.clear()
        self.assertEqual(asm.session.robot.base.read_state(), "ok")

        asm2 = _asm(with_fault_api=True)
        s2 = BaseDisconnect()
        s2.inject(asm2)
        self.assertIn("底盘断连", asm2.session.robot.base.fault)
        s2.clear()
        self.assertEqual(asm2.session.robot.base.fault, "")

    def test_pose_jump_applies_at_scan_match_layer(self) -> None:
        from emb_eval.fault_scenarios import PoseJump

        asm = _asm()
        s = PoseJump(Pose2D(0.5, 0.0, 0.0))
        s.inject(asm)
        self.assertAlmostEqual(asm.agent.localizer.inner.pose2d().x_m, 1.5)
        s.clear()
        self.assertAlmostEqual(asm.agent.localizer.inner.pose2d().x_m, 1.0)

    def test_supervisor_silent_blocks_heartbeat(self) -> None:
        from emb_eval.fault_scenarios import SupervisorSilent

        asm = _asm()
        s = SupervisorSilent()
        s.inject(asm)
        asm.heartbeat.link.heartbeat(1)
        self.assertEqual(asm.heartbeat.link.sent, [])
        s.clear()
        asm.heartbeat.link.heartbeat(2)
        self.assertEqual(asm.heartbeat.link.sent, [2])

    def test_missing_prerequisites_rejected(self) -> None:
        from emb_eval.fault_scenarios import LidarDropout, PoseJump, SupervisorSilent

        asm = _asm()
        asm.agent.navigator.scan = None
        asm.agent.localizer = None
        asm.heartbeat = None
        for s in (LidarDropout(), PoseJump(), SupervisorSilent()):
            with self.subTest(s.name), self.assertRaises(ValueError):
                s.inject(asm)


if __name__ == "__main__":
    unittest.main()
