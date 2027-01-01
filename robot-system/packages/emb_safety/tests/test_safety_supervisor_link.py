"""安全监督接入主链路（差距 v7 G1）：业务心跳驱动、指令复核包装、锁存后只允许保持。"""

from __future__ import annotations

import time
import unittest
from dataclasses import dataclass
from typing import Any

import numpy as np

from emb_core.types import JointCommand
from emb_safety.supervisor import SafetySupervisor, SupervisorConfig
from emb_safety.supervisor_link import (
    HeartbeatSender,
    LocalLink,
    SupervisedRobot,
    config_from_safety,
)


@dataclass
class _State:
    position_rad: np.ndarray


class _Arm:
    def __init__(self) -> None:
        self.q = np.zeros(2)

    def read_state(self) -> _State:
        return _State(self.q.copy())


class _Obs:
    def __init__(self, arms: dict[str, _Arm]) -> None:
        self.joints = {k: a.read_state() for k, a in arms.items()}


class _Robot:
    def __init__(self) -> None:
        self.arms = {"left": _Arm()}
        self.sent: list[JointCommand] = []
        self.cameras: dict[str, Any] = {}

    def read_observation(self) -> _Obs:
        return _Obs(self.arms)

    def send_arm_command(self, arm: str, cmd: JointCommand) -> None:
        self.sent.append(cmd)
        if not cmd.hold:
            self.arms[arm].q = np.asarray(cmd.position_rad, float)


class _Chain:
    joint_limits = ([-1.0, -1.0], [1.0, 1.0])
    max_rad_s = [3.0, 3.0]


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class SupervisedRobotTest(unittest.TestCase):
    def make(self) -> tuple[SupervisedRobot, SafetySupervisor, _Robot, Clock]:
        clk = Clock()
        cfg = config_from_safety({"left": _Chain()}, heartbeat_timeout_s=0.25)
        sup = SafetySupervisor(cfg)
        robot = _Robot()
        link = LocalLink(sup, clock=clk)
        link.heartbeat(1)
        return SupervisedRobot(robot, link), sup, robot, clk

    def test_config_from_safety_widens_limits(self) -> None:
        cfg = config_from_safety({"left": _Chain()})
        self.assertAlmostEqual(cfg.joint_upper_rad["left"][0], 1.02)
        self.assertAlmostEqual(cfg.joint_max_step_rad["left"][0], 3.0 / 30 * 1.5)

    def test_review_rejects_and_holds(self) -> None:
        sr, sup, robot, _ = self.make()
        sr.read_observation()  # 监督方拿到当前关节状态
        sr.send_arm_command("left", JointCommand(position_rad=np.array([0.05, 0.0])))
        self.assertFalse(robot.sent[-1].hold)
        sr.send_arm_command("left", JointCommand(position_rad=np.array([1.5, 0.0])))  # 越限
        self.assertTrue(robot.sent[-1].hold)
        self.assertEqual((sr.rejected, sr.last_reason), (1, "joint_upper"))
        sr.send_arm_command("left", JointCommand(position_rad=np.array([0.9, 0.0])))  # 单步过大
        self.assertEqual(sr.last_reason, "joint_step")
        sup.trip("operator")
        sr.send_arm_command("left", JointCommand(position_rad=np.array([0.05, 0.0])))
        self.assertTrue(robot.sent[-1].hold)
        self.assertEqual(sr.last_reason, "latched")
        # 保持指令总是放行（锁存时也要能让手臂停住）
        n = len(robot.sent)
        sr.send_arm_command("left", JointCommand(position_rad=np.zeros(2), hold=True))
        self.assertEqual(len(robot.sent), n + 1)

    def test_passthrough_attributes(self) -> None:
        sr, _, robot, _ = self.make()
        self.assertIs(sr.arms, robot.arms)
        self.assertIs(sr.inner, robot)


class HeartbeatTest(unittest.TestCase):
    def test_business_driven_heartbeat(self) -> None:
        clk = Clock()
        sup = SafetySupervisor(SupervisorConfig(heartbeat_timeout_s=0.25))
        hb = HeartbeatSender(LocalLink(sup, clock=clk), rate_hz=200.0)
        hb.start()
        try:
            hb.beat()
            time.sleep(0.05)
            sup.step(clk.t + 0.1)
            self.assertFalse(sup.state.latched)
            # 业务不再 beat：发送线程仍在跑，但序号不变 → 监督方收不到新心跳 → 超时锁存
            clk.t = 1.0
            time.sleep(0.05)
            sup.step(clk.t)
            self.assertTrue(sup.state.latched)
            self.assertIn("heartbeat_lost", sup.state.reasons)
        finally:
            hb.stop()


if __name__ == "__main__":
    unittest.main()
