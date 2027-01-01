"""阶段 A′ 缺陷回归：开机时安全监督已锁存，服务却报 IDLE；/reset 不解除监督锁存；看门狗开机第一拍即锁存。

修复前：
- `RobotService.boot()` 不检查急停 / 监督方 → 锁存时仍报 IDLE（显示正常，实际所有手臂指令被拒）；
- `reset()` 只复位急停与安全链，不复位监督方；
- 监督方初始 last_heartbeat = -inf，看门狗第一拍就以 heartbeat_lost 锁存。
"""

from __future__ import annotations

import time
import unittest
from typing import Any

from emb_safety.estop import SoftwareEStop
from emb_safety.supervisor import SafetySupervisor, SupervisorConfig
from emb_safety.supervisor_link import HeartbeatSender, LocalLink


def _load_fakes() -> Any:
    """复用 test_apps_robot_service.py 的替身（测试目录不是包，按路径加载）。"""
    import importlib.util
    from pathlib import Path

    p = Path(__file__).with_name("test_apps_robot_service.py")
    spec = importlib.util.spec_from_file_location("_robot_service_fakes", p)
    assert spec is not None and spec.loader is not None
    import sys

    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass 需要在 sys.modules 中找到所属模块
    spec.loader.exec_module(mod)
    return mod


_F = _load_fakes()
FakeAgent, FakeMission = _F.FakeAgent, _F.FakeMission


def _service(estop: SoftwareEStop | None = None) -> Any:
    from emb_apps.robot_service import RobotService

    agent = FakeAgent()
    mission = FakeMission()
    mission.agent = agent
    svc = RobotService(agent, mission, estop or SoftwareEStop(), health_period_s=0.05)
    svc.health.checks = []
    return svc, agent


class BootSupervisorTest(unittest.TestCase):
    def test_boot_faults_when_supervisor_latched(self) -> None:
        from emb_apps.robot_service import RobotState

        svc, _ = _service()
        sup = SafetySupervisor(SupervisorConfig(heartbeat_timeout_s=0.2))
        sup.trip("heartbeat_lost")
        svc.supervisor_status_fn = lambda: {
            "latched": sup.state.latched,
            "reasons": list(sup.state.reasons),
        }
        self.assertFalse(svc.boot())
        self.assertIs(svc.state, RobotState.FAULT)
        self.assertIn("heartbeat_lost", svc.fault_reason)

    def test_boot_faults_when_estop_latched(self) -> None:
        from emb_apps.robot_service import RobotState

        estop = SoftwareEStop()
        svc, _ = _service(estop)
        estop.trigger("safety_supervisor")
        self.assertFalse(svc.boot())
        self.assertIs(svc.state, RobotState.FAULT)

    def test_reset_clears_supervisor_after_heartbeat_recovers(self) -> None:
        from emb_apps.robot_service import RobotState

        sup = SafetySupervisor(SupervisorConfig(heartbeat_timeout_s=0.5))
        estop = SoftwareEStop()
        svc, _ = _service(estop)
        svc.supervisor_status_fn = lambda: {
            "latched": sup.state.latched,
            "reasons": list(sup.state.reasons),
        }
        svc.supervisor_reset_fn = lambda: sup.reset("", time.monotonic())
        sup.trip("heartbeat_lost")
        self.assertFalse(svc.boot())
        # 心跳未恢复：监督方拒绝复位，服务保持 FAULT
        self.assertFalse(svc.reset(user="op", note="test"))
        self.assertTrue(sup.state.latched)
        # 心跳恢复后复位成功
        sup.on_heartbeat(1, time.monotonic())
        self.assertTrue(svc.reset(user="op", note="test"))
        self.assertFalse(sup.state.latched)
        self.assertIs(svc.state, RobotState.IDLE)


class BootHeartbeatTest(unittest.TestCase):
    def _wired(self, boot_s: float, max_s: float) -> Any:
        import threading

        sup = SafetySupervisor(SupervisorConfig(heartbeat_timeout_s=0.3))
        estop = SoftwareEStop()
        sup._hold = lambda: estop.trigger("safety_supervisor")
        link = LocalLink(sup)
        hb = HeartbeatSender(link, rate_hz=50)
        hb.beat()
        link.heartbeat(1)
        hb.start()
        stop = threading.Event()

        def _wd() -> None:
            while not stop.wait(0.02):
                sup.step(time.monotonic())

        threading.Thread(target=_wd, daemon=True).start()
        svc, agent = _service(estop)
        agent.heartbeat = hb
        svc.supervisor_status_fn = lambda: {
            "latched": sup.state.latched,
            "reasons": list(sup.state.reasons),
        }
        svc.boot_heartbeat_max_s = max_s
        svc._self_check = lambda: (time.sleep(boot_s), (True, ""))[1]  # 慢自检
        return svc, sup, lambda: (stop.set(), hb.stop())

    def test_slow_boot_does_not_trip_supervisor(self) -> None:
        """首次开机健康线程未启动、自检耗时 > 监督超时：修复前锁存 → FAULT。"""
        from emb_apps.robot_service import RobotState

        svc, sup, close = self._wired(boot_s=1.0, max_s=10.0)
        try:
            self.assertTrue(svc.boot())
            self.assertIs(svc.state, RobotState.IDLE)
            self.assertFalse(sup.state.latched)
        finally:
            close()

    def test_boot_hang_beyond_cap_still_trips(self) -> None:
        """开机卡住超过代发心跳上限 → 监督照样锁存（看门狗语义不被开机心跳掏空）。"""
        from emb_apps.robot_service import RobotState

        svc, sup, close = self._wired(boot_s=1.2, max_s=0.2)
        try:
            self.assertFalse(svc.boot())
            self.assertIs(svc.state, RobotState.FAULT)
            self.assertTrue(sup.state.latched)
        finally:
            close()


class WatchdogPrimeTest(unittest.TestCase):
    def test_assembly_primes_heartbeat_before_watchdog(self) -> None:
        """装配里"先送一拍心跳再启动看门狗"的语义：送过一拍后，超时内 step 不锁存；超时后仍锁存。"""
        sup = SafetySupervisor(SupervisorConfig(heartbeat_timeout_s=0.3))
        link = LocalLink(sup)
        hb = HeartbeatSender(link)
        hb.beat()
        link.heartbeat(1)
        sup.step(time.monotonic())
        self.assertFalse(sup.state.latched)
        sup.step(time.monotonic() + 1.0)
        self.assertTrue(sup.state.latched)

    def test_unprimed_supervisor_latches_on_first_step(self) -> None:
        """修复前的行为（说明为什么需要预送心跳）。"""
        sup = SafetySupervisor(SupervisorConfig(heartbeat_timeout_s=0.3))
        sup.step(time.monotonic())
        self.assertTrue(sup.state.latched)


class HostResourcesConfigTest(unittest.TestCase):
    def test_unknown_field_rejected_and_default_kept(self) -> None:
        from emb_apps.resources import ResourceConfig, resource_config_from

        self.assertEqual(resource_config_from(None), ResourceConfig())  # 不配置 = 默认值
        self.assertEqual(ResourceConfig().temp_crit_c, 92.0)  # 真机默认值不变
        self.assertEqual(resource_config_from({"temp_crit_c": 100}).temp_crit_c, 100.0)
        with self.assertRaises(ValueError):
            resource_config_from({"temp_crit": 100})  # 拼错键名


if __name__ == "__main__":
    unittest.main()
