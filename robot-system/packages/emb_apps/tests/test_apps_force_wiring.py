"""力觉接入点（docs/history/integration-readiness-todo.md P2-3）：SimFtSensor → agent.wrench() → force_skills。

替身机器人（不启动 MuJoCo）：末端位置由 move_to 记录，接触力由一个"桌面在 z=0"的简单模型给出。
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np


def _agent_with_sensor(contact):  # type: ignore[no-untyped-def]
    from emb_apps.humanoid import HumanoidAgent
    from emb_hal.ft_sensor import SimFtSensor

    # 关闭低通：本测试中两次读数之间只过了微秒级墙钟时间，滤波会让力读数严重滞后（真机按传感器采样率运行）
    ft = SimFtSensor(contact=contact, name="wrist", filter_tau_s=0.0)
    ft.connect()
    robot = SimpleNamespace(ft_sensors={"wrist": ft})
    agent = HumanoidAgent.__new__(HumanoidAgent)  # 只测力觉入口，不构造完整智能体
    agent.session = SimpleNamespace(robot=robot)
    return agent


class ForceWiringTest(unittest.TestCase):
    def test_guarded_move_contacts_table_through_agent(self) -> None:
        from emb_skills.force_skills import guarded_move

        state = {"p": np.array([0.0, 0.0, 0.05])}
        # 桌面在 z = 0：穿入深度 × 刚度 2000 N/m 作为竖直反力（传感器系 = 世界系，+z 向上）
        agent = _agent_with_sensor(
            lambda: [0.0, 0.0, max(0.0, -state["p"][2]) * 2000.0, 0.0, 0.0, 0.0]
        )

        def move_to(p: np.ndarray) -> bool:
            state["p"] = np.asarray(p, float)
            return True

        ok, info = guarded_move(
            move_to, agent.force_reader(), state["p"], (0, 0, -1), max_dist=0.1, f_stop=5.0
        )
        self.assertTrue(ok, info)
        self.assertEqual(info["reason"], "contact")
        self.assertLess(
            float(np.asarray(info["position"])[2]), 0.0
        )  # 接触发生在桌面以下（穿入产生力）
        self.assertGreater(float(np.asarray(info["position"])[2]), -0.01)

    def test_wipe_runs_through_agent(self) -> None:
        from emb_skills.force_skills import wipe

        state = {"p": np.array([0.0, 0.0, 0.0])}
        agent = _agent_with_sensor(
            lambda: [0.0, 0.0, max(0.0, -state["p"][2]) * 2000.0, 0.0, 0.0, 0.0]
        )

        def move_to(p: np.ndarray) -> bool:
            state["p"] = np.asarray(p, float)
            return True

        ok, info = wipe(
            move_to, agent.force_reader(), [(0.0, 0.0), (0.1, 0.0)], z0=0.0, f_target=8.0
        )
        self.assertTrue(ok, info)
        self.assertGreater(int(info["samples"]), 10)

    def test_no_sensor_fails_explicitly(self) -> None:
        from emb_apps.humanoid import HumanoidAgent
        from emb_core.errors import HardwareError

        agent = HumanoidAgent.__new__(HumanoidAgent)
        agent.session = SimpleNamespace(robot=SimpleNamespace(ft_sensors={}))
        self.assertIsNone(agent.wrench())
        with self.assertRaises(HardwareError) as cm:
            agent.force_reader()
        self.assertIn("no_force_sensor", str(cm.exception))

    def test_overload_stops_force_skill(self) -> None:
        """迭代 v14：守护移动压过头触发过载 → 读数抛 force_overload，技能不再继续下压。"""
        from emb_core.errors import HardwareError
        from emb_skills.force_skills import guarded_move

        state = {"p": np.array([0.0, 0.0, 0.0])}
        agent = _agent_with_sensor(
            lambda: [0.0, 0.0, max(0.0, -state["p"][2]) * 20000.0, 0.0, 0.0, 0.0]
        )
        ft = agent.session.robot.ft_sensors["wrist"]
        ft.overload_n = 30.0

        def move_to(p: np.ndarray) -> bool:
            state["p"] = np.asarray(p, float)
            return True

        with self.assertRaises(HardwareError) as cm:
            # 阈值故意设得很高（接触检测不会先触发），模拟"检测失效 → 一直压"
            guarded_move(
                move_to, agent.force_reader(), state["p"], (0, 0, -1), max_dist=0.05, f_stop=500.0
            )
        self.assertIn("force_overload", str(cm.exception))
        self.assertTrue(agent.force_overloaded())
        state["p"] = np.array([0.0, 0.0, 0.01])  # 抬起卸载
        self.assertTrue(ft.reset_overload())
        self.assertFalse(agent.force_overloaded())

    def test_multiple_sensors_require_name(self) -> None:
        from emb_apps.humanoid import HumanoidAgent
        from emb_hal.ft_sensor import SimFtSensor

        a, b = SimFtSensor(name="l"), SimFtSensor(name="r")
        a.connect()
        b.connect()
        agent = HumanoidAgent.__new__(HumanoidAgent)
        agent.session = SimpleNamespace(robot=SimpleNamespace(ft_sensors={"l": a, "r": b}))
        with self.assertRaises(ValueError):
            agent.wrench()
        self.assertIsNotNone(agent.wrench("r"))


if __name__ == "__main__":
    unittest.main()
