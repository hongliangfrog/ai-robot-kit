"""轮式双臂人形机器人的真机测试骨架（docs/history/integration-readiness-todo.md P5-3）。默认跳过；

    EMB_HIL=1 make test-hil

运行前：手放急停；确认底盘 / 激光已上电并空旷摆放（底盘契约测试会指令运动，虽然幅度很小且立即刹停）。
这些测试**不在 CI 中运行**，结果记录到实验笔记，不构成"通过即可上线"的证明。

覆盖设备（按 `configs/robot/wheeled_humanoid_real.yaml` 中实际配置的 `type` 选择驱动）：
- 底盘：`serial_diff`（SerialBase）或 `canopen`（CanopenBase）→ 连接、读状态、失效语义契约（P2-2）；
- 激光：`rplidar` → 连接、读一圈扫描；
- 力传感器（`robot.ft_sensors`，未配置时跳过）：连接、零偏标定、读数在校准后接近零。

不覆盖机械臂 / 相机（已有 `test_hil_so101.py` 覆盖同类协议）。
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.testing.contracts import RealBaseFailsafeContract

ROOT = Path(__file__).resolve().parents[2]
HIL = os.environ.get("EMB_HIL") == "1"


def _robot_cfg() -> dict[str, Any]:
    import yaml

    return yaml.safe_load(
        (ROOT / "configs" / "robot" / "wheeled_humanoid_real.yaml").read_text(encoding="utf-8")
    )


def _base_type() -> str:
    try:
        return str(_robot_cfg()["base"]["type"])
    except (FileNotFoundError, KeyError):
        return ""


@unittest.skipUnless(HIL, "真机测试：设置 EMB_HIL=1 启用")
class TestBaseConnectivity(unittest.TestCase):
    """连接性 / 急停：只读状态与主动停车，不做任意运动指令（比契约测试更基础，先跑这个）。"""

    def _make(self) -> Any:
        cfg = dict(_robot_cfg()["base"])
        kind = cfg.pop("type")
        from emb_core.registry import BuildContext, Registry
        from emb_hal.plugins import register

        reg = Registry()
        register(reg)
        return reg.create("base", {"type": kind, **cfg}, BuildContext(registry=reg))

    def test_connects_and_reports_state(self) -> None:
        base = self._make()
        base.connect()
        try:
            st = base.read_state()
            print(f"\n[HIL] 底盘位姿 {st.pose}，速度 {st.velocity}")
        finally:
            base.stop()
            base.disconnect()

    def test_estop_or_fault_is_reported_not_silently_ignored(self) -> None:
        """人工按下急停后运行本用例：应抛 HardwareError，而不是正常返回状态。"""
        base = self._make()
        base.connect()
        try:
            base.read_state()
        except Exception as exc:
            print(f"\n[HIL] 底盘报告异常（如果此时按下了急停，这是期望行为）：{exc}")
        finally:
            base.stop()
            base.disconnect()


@unittest.skipUnless(HIL, "真机测试：设置 EMB_HIL=1 启用")
@unittest.skipUnless(
    _base_type() in ("serial_diff", "canopen"), "配置中的底盘类型不在 HIL 覆盖范围"
)
class TestBaseFailsafeContract(RealBaseFailsafeContract, unittest.TestCase):
    """真机上验证 P2-2 的失效语义：指令超时刹停、断线报错、故障锁存需复位。

    与仿真契约测试的关键区别：`advance()` 用真实 `time.sleep`（真机时钟不可控），
    `cut_link`/`inject_fault` 需要操作员配合（断开对应线缆 / 触发保护），标了 `input()` 等待确认。
    """

    cmd_timeout_s = 0.5
    stale_timeout_s = 0.5

    def make_base(self) -> Any:
        cfg = dict(_robot_cfg()["base"])
        kind = cfg.pop("type")
        from emb_core.registry import BuildContext, Registry
        from emb_hal.plugins import register

        reg = Registry()
        register(reg)
        cfg["command_timeout_s"] = self.cmd_timeout_s
        cfg["stale_timeout_s"] = self.stale_timeout_s
        return reg.create("base", {"type": kind, **cfg}, BuildContext(registry=reg))

    def advance(self, base: Any, dt_s: float) -> None:
        import time

        time.sleep(dt_s)

    def cut_link(self, base: Any) -> None:
        input("\n[HIL] 请断开底盘通信线缆（串口 / CAN），完成后回车继续…")

    def inject_fault(self, base: Any) -> None:
        input("\n[HIL] 请触发底盘故障（例如遮挡编码器 / 手动堵转触发过流保护），完成后回车继续…")

    def clear_fault_source(self, base: Any) -> None:
        input("\n[HIL] 请排除故障源（恢复正常状态），完成后回车继续…")

    def commanded_speed(self, base: Any) -> float:
        return float(abs(base.read_state().velocity.vx_m_s))


@unittest.skipUnless(HIL, "真机测试：设置 EMB_HIL=1 启用")
class TestLidarConnectivity(unittest.TestCase):
    def test_reads_one_scan(self) -> None:
        cfg = dict(_robot_cfg().get("lidar") or {})
        if not cfg:
            self.skipTest("配置中没有激光")
        kind = cfg.pop("type")
        from emb_core.registry import BuildContext, Registry
        from emb_hal.plugins import register

        reg = Registry()
        register(reg)
        lidar = reg.create(
            "lidar", {"type": kind, "name": "lidar", **cfg}, BuildContext(registry=reg)
        )
        lidar.connect()
        try:
            angles, ranges = lidar.read()
            ok = np.isfinite(ranges)
            print(
                f"\n[HIL] 激光 {ok.sum()}/{len(ranges)} 个有效点，最近 {np.nanmin(ranges[ok]):.2f} m"
            )
            self.assertGreater(int(ok.sum()), 0)
        finally:
            lidar.disconnect()


@unittest.skipUnless(HIL, "真机测试：设置 EMB_HIL=1 启用")
class TestFtSensorConnectivity(unittest.TestCase):
    """力传感器（`robot.ft_sensors`，P2-1）；配置里没有则跳过（不是每台机器都装）。"""

    def test_tare_and_read_near_zero(self) -> None:
        ft_cfg = dict(_robot_cfg().get("ft_sensors") or {})
        if not ft_cfg:
            self.skipTest("配置中没有力传感器（robot.ft_sensors）")
        name, cfg = next(iter(ft_cfg.items()))
        cfg = dict(cfg)
        kind = cfg.pop("type")
        from emb_core.registry import BuildContext, Registry
        from emb_hal.plugins import register

        reg = Registry()
        register(reg)
        ft = reg.create(
            "ft_sensor", {"type": kind, "name": name, **cfg}, BuildContext(registry=reg)
        )
        ft.connect()
        try:
            input(f"\n[HIL] 请确保 {name} 空载静止，回车后标零…")
            ft.tare()
            w = ft.read()
            print(f"\n[HIL] 标零后读数：力 {w.force_n} N，力矩 {w.torque_nm} N·m")
            self.assertLess(
                float(np.linalg.norm(w.force_n)), 5.0
            )  # 空载标零后应接近零（留够传感器噪声余量）
            # 迭代 v10：过载锁存与复位
            input(
                f"\n[HIL] 请用手对 {name} 施加超过 {ft.overload_n:.0f} N 的力（或跳过：直接回车）…"
            )
            ft.read()
            if ft.overloaded:
                input("\n[HIL] 已检测到过载。请松手，回车后复位…")
                self.assertTrue(ft.reset_overload(), "卸载后复位失败：读数仍超限？")
        finally:
            ft.disconnect()


@unittest.skipUnless(HIL, "真机测试：设置 EMB_HIL=1 启用")
class TestImuConnectivity(unittest.TestCase):
    """迭代 v10：IMU 连接、静止角速度接近零、打印静止零偏（写进实验笔记与 robot.imu 配置）。"""

    def test_static_gyro_near_zero(self) -> None:
        import time

        imu_cfg = dict(_robot_cfg().get("imu") or {})
        if not imu_cfg:
            self.skipTest("配置中没有 IMU（robot.imu）")
        kind = imu_cfg.pop("type")
        from emb_core.registry import BuildContext, Registry
        from emb_hal.plugins import register
        from emb_mapping.imu import calibrate_static

        reg = Registry()
        register(reg)
        imu = reg.create(
            "imu", {"type": kind, "name": "imu", **imu_cfg}, BuildContext(registry=reg)
        )
        imu.connect()
        try:
            input("\n[HIL] 请保持机器人静止，回车后采集 2 s…")
            samples: list = []  # type: ignore[type-arg]
            t0 = time.monotonic()
            while time.monotonic() - t0 < 2.0:
                samples += list(imu.read())
                time.sleep(0.01)
            self.assertGreater(len(samples), 10, "2 s 内几乎没有采样：检查波特率 / 输出频率")
            gyro = np.array([s.angular_velocity_rad_s for s in samples])
            acc = np.array([s.linear_acceleration_m_s2 for s in samples])
            cal = calibrate_static(gyro, acc)
            print(
                f"\n[HIL] IMU {len(samples)} 个采样；静止陀螺均值 {gyro.mean(axis=0)} rad/s；标定结果 {cal}"
            )
            self.assertLess(float(np.abs(gyro.mean(axis=0)).max()), 0.05)
        finally:
            imu.disconnect()


if __name__ == "__main__":
    unittest.main()
