"""IMU（集成待办第三轮 v1）：SimImu 满足 Imu 协议、陀螺积分得到正确偏航增量、注册表与 RobotAssembly 接入。"""

from __future__ import annotations

import math
import unittest


class SimImuTest(unittest.TestCase):
    def _imu(self, **kw):  # type: ignore[no-untyped-def]
        from emb_hal.imu import SimImu

        state = {"t": 0.0, "yaw": 0.0}
        imu = SimImu(lambda: state["yaw"], clock=lambda: state["t"], rate_hz=100.0, **kw)
        imu.connect()
        return imu, state

    def test_protocol_and_requires_connect(self) -> None:
        from emb_core.errors import DeviceNotConnectedError
        from emb_core.interfaces import Imu
        from emb_hal.imu import SimImu

        imu = SimImu(lambda: 0.0)
        self.assertIsInstance(imu, Imu)
        with self.assertRaises(DeviceNotConnectedError):
            imu.read()

    def test_samples_cover_interval_at_rate(self) -> None:
        imu, st = self._imu()
        self.assertEqual(list(imu.read()), [])  # 第一次调用只建立基准
        st["t"], st["yaw"] = 0.5, 0.25
        s = list(imu.read())
        self.assertEqual(len(s), 50)
        self.assertAlmostEqual(float(s[0].angular_velocity_rad_s[2]), 0.5, places=6)
        self.assertAlmostEqual(s[-1].stamp_s, 0.5)
        self.assertAlmostEqual(float(s[0].linear_acceleration_m_s2[2]), 9.81)

    def test_integrator_recovers_yaw_delta_and_bias(self) -> None:
        from emb_hal.imu import GyroYawIntegrator

        imu, st = self._imu(gyro_bias_rad_s=0.01)
        g = GyroYawIntegrator(imu, bias_rad_s=0.01)
        self.assertIsNone(g())  # 没有采样 → None（EKF 用轮速）
        total = 0.0
        for k in range(1, 11):  # 1 s 内匀速转 90°
            st["t"], st["yaw"] = 0.1 * k, math.pi / 2 * 0.1 * k
            d = g()
            total += d or 0.0
        self.assertAlmostEqual(total, math.pi / 2, delta=0.02)

    def test_online_bias_converges_when_static(self) -> None:
        """迭代 v26：静止时零偏收敛到真实值；随后匀速转动时不更新。"""
        from emb_hal.imu import GyroYawIntegrator

        imu, st = self._imu(gyro_bias_rad_s=0.01, gyro_noise_rad_s=0.001)
        g = GyroYawIntegrator(imu, online_bias=True, bias_alpha=0.2)
        g()
        for k in range(1, 60):
            st["t"] = 0.1 * k
            g()
        self.assertAlmostEqual(g.bias_rad_s, 0.01, delta=0.002)
        b = g.bias_rad_s
        for k in range(60, 80):  # 转动（2 rad/s 不满足静止条件）
            st["t"], st["yaw"] = 0.1 * k, 0.2 * (k - 59)
            g()
        self.assertAlmostEqual(g.bias_rad_s, b, places=9)

    def test_online_bias_rejects_implausible(self) -> None:
        from emb_hal.imu import GyroYawIntegrator

        imu, st = self._imu(gyro_bias_rad_s=0.08)  # 超过 BIAS_LIMIT：视为异常
        g = GyroYawIntegrator(imu, online_bias=True, bias_alpha=0.5)
        g()
        for k in range(1, 10):
            st["t"] = 0.1 * k
            g()
        self.assertEqual(g.bias_rad_s, 0.0)
        self.assertGreater(g.bias_rejects, 0)

    def test_integrator_wraps_across_pi(self) -> None:
        from emb_hal.imu import GyroYawIntegrator

        imu, st = self._imu()
        g = GyroYawIntegrator(imu)
        st["yaw"] = 3.1
        g()
        st["t"], st["yaw"] = 0.1, -3.1  # 真实只转了 +0.083 rad（跨 ±π）
        g()
        st["t"], st["yaw"] = 0.2, -3.0
        d = g()
        self.assertIsNotNone(d)
        self.assertGreater(float(d), 0.0)
        self.assertLess(float(d), 0.2)

    def test_integrator_survives_read_error(self) -> None:
        from emb_hal.imu import GyroYawIntegrator, SimImu

        imu = SimImu(lambda: 0.0)
        g = GyroYawIntegrator(imu)  # 未连接：read 抛错
        self.assertIsNone(g())
        self.assertIsNone(g())
        self.assertEqual(g.errors, 2)
        self.assertEqual(g.consecutive_errors, 2)  # 迭代 v15：健康监控据此告警
        self.assertIn("DeviceNotConnectedError", g.last_error)
        imu.connect()
        g()
        self.assertEqual(g.consecutive_errors, 0)  # 恢复后清零


class ImuRegistryTest(unittest.TestCase):
    def test_robot_assembly_builds_sim_imu(self) -> None:
        from emb_core.clock import SimClock
        from emb_core.registry import BuildContext, Registry
        from emb_hal.imu import SimImu
        from emb_hal.plugins import register
        from emb_hal.robot import RobotAssembly

        reg = Registry()
        register(reg)
        robot = RobotAssembly.from_config(
            {"base": {"type": "sim_base"}, "imu": {"type": "sim"}},
            BuildContext(registry=reg, clock=SimClock()),
        )
        self.assertIsInstance(robot.imu, SimImu)
        self.assertIsNone(
            RobotAssembly.from_config(
                {"base": {"type": "sim_base"}}, BuildContext(registry=reg, clock=SimClock())
            ).imu
        )


if __name__ == "__main__":
    unittest.main()
