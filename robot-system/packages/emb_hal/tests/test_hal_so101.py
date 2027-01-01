"""SO-101 适配器（lerobot 0.6 接口）：用假设备覆盖读写、单位换算、标定检查、遥测与故障，不需要硬件。

假设备 `FakeSOFollower` 按 lerobot 0.6.1 `SOFollower` 的公开行为编写（2026-10-31 对照源码）：
`calibration` / `calibration_fpath` / `connect(calibrate)` / `is_calibrated` / `get_observation()` /
`send_action()`（按 `max_relative_target` 裁剪并返回实际下发值）/ `bus.sync_read(reg, motors, normalize, num_retry)`。
最后一组测试在装了 lerobot 的环境（训练 venv）里用真实配置类核对参数名。
"""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, DeviceNotConnectedError, HardwareError, ValidationError
from emb_core.types import JointCommand
from emb_hal.so101 import DEFAULT_JOINTS, SO101Arm


class FakeBus:
    def __init__(self, n: int) -> None:
        self.regs: dict[str, list[float]] = {
            "Present_Temperature": [35.0] * n,
            "Present_Voltage": [120.0] * n,  # 0.1 V → 12.0 V
            "Present_Load": [100.0] * n,  # 千分比
            "Present_Current": [50.0] * n,  # 6.5 mA → 325 mA
            "Status": [0.0] * n,
        }
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail: set[str] = set()

    def sync_read(self, reg: str, motors: list[str], **kw: Any) -> dict[str, float]:
        self.calls.append((reg, kw))
        if reg in self.fail:
            raise ConnectionError("Incorrect status packet!")
        return dict(zip(motors, self.regs[reg], strict=True))


class FakeSOFollower:
    def __init__(self, kwargs: dict[str, Any], calibrated: bool = True, eeprom_ok: bool = True):
        self.kwargs = kwargs
        self.calibration = {"shoulder_pan": object()} if calibrated else {}
        self.calibration_fpath = Path("/tmp/cal") / f"{kwargs['id']}.json"
        self._eeprom_ok = eeprom_ok
        self.connected = False
        self.connect_args: list[bool] = []
        self.pos = {f"{j}.pos": 0.0 for j in DEFAULT_JOINTS}
        self.pos["gripper.pos"] = 50.0
        self.sent: list[dict[str, float]] = []
        self.bus = FakeBus(len(DEFAULT_JOINTS))
        self.fail_read = False

    @property
    def is_calibrated(self) -> bool:
        return self._eeprom_ok

    def connect(self, calibrate: bool = True) -> None:
        self.connect_args.append(calibrate)
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def get_observation(self) -> dict[str, float]:
        if self.fail_read:
            raise ConnectionError("Failed to sync read 'Present_Position'")
        return dict(self.pos)

    def get_action(self) -> dict[str, float]:
        return dict(self.pos)

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        mrt = self.kwargs.get("max_relative_target")
        out = {}
        for k, v in action.items():
            if mrt is not None:
                cur = self.pos[k]
                v = cur + max(-mrt, min(mrt, v - cur))
            out[k] = v
        self.sent.append(out)
        self.pos.update(out)
        return out


LIM = dict(lower_rad=[-2.0, -1.8, -1.6, -1.8, -2.8, 0.0], upper_rad=[2.0, 1.8, 1.6, 1.8, 2.8, 1.5])


def make(**kw: Any) -> tuple[SO101Arm, dict[str, FakeSOFollower]]:
    box: dict[str, FakeSOFollower] = {}
    opts = {k: kw.pop(k) for k in ("calibrated", "eeprom_ok") if k in kw}

    def factory(role: str, kwargs: dict[str, Any]) -> FakeSOFollower:
        box["dev"] = FakeSOFollower(kwargs, **opts)
        box["role"] = role  # type: ignore[assignment]
        return box["dev"]

    params: dict[str, Any] = {"port": "/dev/so101_arm", "device_id": "arm1", **LIM}
    params.update(kw)
    return SO101Arm(device_factory=factory, **params), box


class SO101ConfigTest(unittest.TestCase):
    def test_requires_port_and_limits(self) -> None:
        with self.assertRaises(ConfigError):
            SO101Arm(port=None, **LIM)
        with self.assertRaises(ConfigError):
            SO101Arm(port="/dev/x", lower_rad=[None] * 6, upper_rad=[1.0] * 6)
        with self.assertRaises(ConfigError):
            SO101Arm(port="/dev/x", lower_rad=[1.0] * 6, upper_rad=[0.0] * 6)
        with self.assertRaises(ConfigError):
            SO101Arm(port="/dev/x", joint_signs=[1, 1, 2, 1, 1, 1], **LIM)
        with self.assertRaises(ConfigError):
            SO101Arm(port="/dev/x", joint_offsets_rad=[0.0] * 5, **LIM)

    def test_device_kwargs_match_lerobot_names(self) -> None:
        arm, _ = make(calibration_dir="~/cal", max_relative_target_deg=5.0)
        kw = arm.device_kwargs()
        self.assertEqual(kw["port"], "/dev/so101_arm")
        self.assertEqual(kw["id"], "arm1")
        self.assertTrue(kw["use_degrees"])
        self.assertTrue(kw["disable_torque_on_disconnect"])
        self.assertEqual(kw["max_relative_target"], 5.0)
        self.assertFalse(str(kw["calibration_dir"]).startswith("~"))


class SO101LifecycleTest(unittest.TestCase):
    def test_connect_never_runs_interactive_calibration(self) -> None:
        arm, box = make()
        arm.connect()
        arm.connect()  # 幂等
        self.assertEqual(box["dev"].connect_args, [False])
        self.assertTrue(arm.is_connected)
        arm.disconnect()
        arm.disconnect()
        self.assertFalse(box["dev"].connected)
        self.assertFalse(arm.is_connected)

    def test_refuses_without_calibration_file(self) -> None:
        arm, box = make(calibrated=False)
        with self.assertRaisesRegex(ConfigError, "标定文件"):
            arm.connect()
        self.assertEqual(box["dev"].connect_args, [])  # 没有上电连接
        self.assertFalse(arm.is_connected)

    def test_refuses_when_eeprom_disagrees(self) -> None:
        arm, box = make(eeprom_ok=False)
        with self.assertRaisesRegex(ConfigError, "不一致"):
            arm.connect()
        self.assertFalse(box["dev"].connected)
        self.assertFalse(arm.is_connected)

    def test_requires_connect(self) -> None:
        arm, _ = make()
        with self.assertRaises(DeviceNotConnectedError):
            arm.read_state()
        with self.assertRaises(DeviceNotConnectedError):
            arm.send_command(JointCommand(position_rad=np.zeros(6)))


class SO101UnitsTest(unittest.TestCase):
    def test_degrees_gripper_signs_offsets_roundtrip(self) -> None:
        arm, box = make(
            joint_signs=[1, -1, 1, 1, -1, 1],
            joint_offsets_rad=[0.0, 0.5, -0.2, 0.0, 0.0, 0.0],
            gripper_range_rad=(0.0, 1.5),
        )
        arm.connect()
        box["dev"].pos.update({"shoulder_lift.pos": 30.0, "gripper.pos": 100.0})
        q = arm.read_state().position_rad
        self.assertAlmostEqual(q[1], -math.radians(30.0) + 0.5, places=9)
        self.assertAlmostEqual(q[2], -0.2, places=9)
        self.assertAlmostEqual(q[5], 1.5, places=9)
        target = np.array([0.3, -0.4, 0.5, -0.6, 0.7, 0.75])
        arm.send_command(JointCommand(position_rad=target))
        sent = box["dev"].sent[-1]
        self.assertAlmostEqual(sent["shoulder_lift.pos"], -math.degrees(-0.4 - 0.5), places=6)
        self.assertAlmostEqual(sent["gripper.pos"], 50.0, places=6)
        np.testing.assert_allclose(arm.read_state().position_rad, target, atol=1e-9)

    def test_clip_to_limits_and_hold(self) -> None:
        arm, box = make()
        arm.connect()
        arm.send_command(JointCommand(position_rad=np.array([9.0, -9.0, 0, 0, 0, 9.0])))
        sent = box["dev"].sent[-1]
        self.assertAlmostEqual(sent["shoulder_pan.pos"], math.degrees(2.0), places=6)
        self.assertAlmostEqual(sent["shoulder_lift.pos"], -math.degrees(1.8), places=6)
        self.assertAlmostEqual(sent["gripper.pos"], 100.0, places=6)
        before = arm.read_state().position_rad
        arm.send_command(JointCommand(position_rad=np.zeros(6), hold=True))
        np.testing.assert_allclose(arm.read_state().position_rad, before, atol=1e-9)

    def test_relative_target_clipping_is_reported(self) -> None:
        arm, _ = make(max_relative_target_deg=5.0)
        arm.connect()
        arm.send_command(JointCommand(position_rad=np.array([1.0, 0, 0, 0, 0, 0.75])))
        self.assertTrue(arm.last_command_clipped)
        assert arm.last_sent_rad is not None
        self.assertAlmostEqual(float(arm.last_sent_rad[0]), math.radians(5.0), places=9)
        arm.send_command(JointCommand(position_rad=arm.read_state().position_rad))
        self.assertFalse(arm.last_command_clipped)

    def test_dimension_and_read_errors(self) -> None:
        arm, box = make()
        arm.connect()
        with self.assertRaises(ValidationError):
            arm.send_command(JointCommand(position_rad=np.zeros(5)))
        box["dev"].fail_read = True
        with self.assertRaises(HardwareError):
            arm.read_state()
        box["dev"].fail_read = False
        del box["dev"].pos["wrist_roll.pos"]
        with self.assertRaisesRegex(HardwareError, "wrist_roll"):
            arm.read_state()

    def test_leader_is_read_only(self) -> None:
        arm, box = make(role="leader")
        arm.connect()
        self.assertEqual(box["role"], "leader")
        self.assertNotIn("max_relative_target", arm.device_kwargs())
        arm.read_state()
        with self.assertRaises(HardwareError):
            arm.send_command(JointCommand(position_rad=np.zeros(6)))


class SO101TelemetryTest(unittest.TestCase):
    def test_units_and_raw_reads(self) -> None:
        arm, box = make(load_to_nm=2.9)
        arm.connect()
        t = arm.telemetry()
        self.assertEqual(t["voltage_v"][0], 12.0)
        self.assertAlmostEqual(t["current_ma"][0], 325.0)
        self.assertTrue(all(kw.get("normalize") is False for _, kw in box["dev"].bus.calls))
        st = arm.read_state()
        assert st.effort_nm is not None
        self.assertAlmostEqual(float(st.effort_nm[0]), 0.1 * 2.9)
        self.assertEqual(arm.check_telemetry(), [])

    def test_no_effort_without_load_calibration(self) -> None:
        arm, _ = make()
        arm.connect()
        self.assertIsNone(arm.read_state().effort_nm)

    def test_over_temperature_low_voltage_over_current(self) -> None:
        arm, box = make(max_current_ma=1000.0)
        arm.connect()
        bus = box["dev"].bus
        bus.regs["Present_Temperature"][2] = 65.0
        bus.regs["Present_Voltage"] = [55.0] * 6
        bus.regs["Present_Current"][1] = 200.0  # 1300 mA
        p = "\n".join(arm.check_telemetry())
        self.assertIn("elbow_flex 舵机温度 65", p)
        self.assertIn("电压 5.5 V", p)
        self.assertIn("shoulder_lift 舵机电流 1300", p)

    def test_status_bits_and_unreadable_telemetry(self) -> None:
        arm, box = make()
        arm.connect()
        bus = box["dev"].bus
        bus.regs["Status"][5] = float((1 << 2) | (1 << 5))
        p = arm.check_telemetry()
        self.assertTrue(any("gripper 舵机报故障：过温、过载" in x for x in p), p)
        bus.fail = {"Present_Temperature", "Present_Voltage", "Status"}
        self.assertTrue(any("读不到舵机遥测" in x for x in arm.check_telemetry()))
        bus.fail = {"Present_Load"}
        arm2, box2 = make(load_to_nm=2.9)
        arm2.connect()
        box2["dev"].bus.fail = {"Present_Load"}
        self.assertIsNone(
            arm2.read_state().effort_nm
        )  # 负载读失败：不上报，由安全链 require_effort 急停


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "需要 lerobot（训练环境）")
class SO101RealLerobotTest(unittest.TestCase):
    """用 lerobot 真实的配置类和设备类核对参数名与"无标定拒绝上电"路径（不打开串口）。"""

    def test_follower_and_leader_construct_and_refuse_uncalibrated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for role in ("follower", "leader"):
                arm = SO101Arm(
                    port="/dev/null_so101",
                    role=role,
                    device_id=f"t_{role}",
                    calibration_dir=tmp,
                    max_relative_target_deg=5.0,
                    **LIM,
                )
                with self.assertRaisesRegex(ConfigError, "标定文件"):
                    arm.connect()
                self.assertFalse(arm.is_connected)


if __name__ == "__main__":
    unittest.main()
