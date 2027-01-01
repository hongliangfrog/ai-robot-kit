"""安全监督 + 人员接近降速（差距 §2 实时与安全隔离）。用假时间驱动，不启动线程。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from emb_safety.proximity import ProximityConfig, speed_scale
from emb_safety.supervisor import SafetySupervisor, SupervisorConfig


def scan(nearest_m: float, at_rad: float = 0.0, n: int = 360) -> tuple[np.ndarray, np.ndarray]:
    a = np.linspace(-math.pi, math.pi, n, endpoint=False)
    r = np.full(n, 5.0)
    r[int(np.argmin(np.abs(a - at_rad)))] = nearest_m
    return a, r


class ProximityTest(unittest.TestCase):
    def test_zones(self) -> None:
        c = ProximityConfig(slow_m=1.0, stop_m=0.35, min_scale=0.25, robot_radius_m=0.25)
        self.assertEqual(speed_scale(*scan(2.0), 0.0, c)[0], 1.0)
        s, d = speed_scale(*scan(0.25 + 0.675), 0.0, c)
        self.assertAlmostEqual(d, 0.675)
        self.assertAlmostEqual(s, 0.25 + 0.75 * 0.5)
        self.assertEqual(speed_scale(*scan(0.5), 0.0, c)[0], 0.0)
        # 障碍在背后、朝前走 → 不降速；全向（手臂工作时）→ 降速
        self.assertEqual(speed_scale(*scan(0.5, at_rad=math.pi), 0.0, c)[0], 1.0)
        self.assertEqual(speed_scale(*scan(0.5, at_rad=math.pi), None, c)[0], 0.0)


class SupervisorTest(unittest.TestCase):
    def make(self) -> tuple[SafetySupervisor, list[str]]:
        calls: list[str] = []
        cfg = SupervisorConfig(
            heartbeat_timeout_s=0.25,
            joint_lower_rad={"left": [-1, -1]},
            joint_upper_rad={"left": [1, 1]},
            joint_max_step_rad={"left": [0.1, 0.1]},
            base_max_linear_m_s=0.3,
        )
        s = SafetySupervisor(
            cfg,
            sto=lambda: calls.append("sto"),
            hold=lambda: calls.append("hold"),
            reset_token="ok",
        )
        return s, calls

    def test_heartbeat_watchdog_latches_and_reset(self) -> None:
        s, calls = self.make()
        s.on_heartbeat(1, 0.0)
        s.step(0.2)
        self.assertFalse(s.state.latched)
        s.on_heartbeat(1, 0.3)  # 重复序号（上层卡住在重放）不算
        s.step(0.3)
        self.assertTrue(s.state.latched)
        self.assertEqual(s.state.reasons, ("heartbeat_lost",))
        self.assertEqual(calls, ["hold", "sto"])
        s.step(0.4)
        self.assertEqual(calls, ["hold", "sto"])  # 锁存期间不重复触发
        self.assertFalse(s.reset("ok", 0.5))  # 心跳还没恢复
        s.on_heartbeat(2, 0.5)
        self.assertFalse(s.reset("wrong", 0.5))
        self.assertTrue(s.reset("ok", 0.55))
        self.assertFalse(s.state.latched)

    def test_joint_command_review(self) -> None:
        s, _ = self.make()
        s.on_heartbeat(1, 0.0)
        s.on_joint_state("left", [0.0, 0.0])
        self.assertEqual(s.check_joint_command("left", [0.05, -0.05]), (True, ""))
        self.assertEqual(s.check_joint_command("left", [1.2, 0.0])[1], "joint_upper")
        self.assertEqual(s.check_joint_command("left", [0.0, -1.5])[1], "joint_lower")
        self.assertEqual(s.check_joint_command("left", [0.5, 0.0])[1], "joint_step")
        self.assertEqual(s.state.rejected_commands, 3)
        self.assertTrue(
            s.check_joint_command("right", [9.0])[0]
        )  # 未配置的手臂不复核（由其配置决定）
        s.trip("operator")
        self.assertEqual(s.check_joint_command("left", [0.0, 0.0]), (False, "latched"))

    def test_base_limits_and_proximity(self) -> None:
        s, _ = self.make()
        s.on_lidar(*scan(5.0), 0.0, now_s=0.0)
        vx, vy, _ = s.limit_base(0.6, 0.0, 0.0, now_s=0.1)
        self.assertAlmostEqual(vx, 0.3)  # 限速
        s.on_lidar(*scan(0.25 + 0.675), 0.0, now_s=0.2)
        vx, _, _ = s.limit_base(0.3, 0.0, 0.0, now_s=0.25)
        self.assertLess(vx, 0.3)  # 有人接近 → 降速
        vx, _, _ = s.limit_base(0.3, 0.0, 0.0, now_s=5.0)
        self.assertAlmostEqual(vx, 0.3 * ProximityConfig().min_scale)  # 激光失效 → 最保守
        s.trip("x")
        self.assertEqual(s.limit_base(0.3, 0.1, 0.5, now_s=5.0), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
