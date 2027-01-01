"""单一装配入口冒烟测试（docs/history/integration-readiness-todo.md P0-4）：替身设备，不启动 MuJoCo，秒级。

验证：每个 profile 都能装配；清单与配置一致；profile 只影响线程 / 服务，不影响挂载了什么；
配置里写了但缺少设备的功能在清单里标为降级。
"""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from emb_core.types import Pose2D

ROOT = Path(__file__).resolve().parents[3]


def _fake_session(with_scan: bool = True):  # type: ignore[no-untyped-def]
    from emb_core.clock import SimClock
    from emb_mapping.occupancy import Box2D, OccupancyGrid
    from emb_mapping.planning import GridPlanner, PlannerConfig
    from emb_skills.navigation import Navigator

    grid = OccupancyGrid.from_boxes([Box2D(1.1, 0.2, 0.1, 0.4)], [-0.5, -1.5, 3.0, 1.5], 0.05)
    planner = GridPlanner(grid, PlannerConfig(robot_radius_m=0.2))
    state = {"pose": Pose2D(0.0, 0.0, 0.0)}
    base = SimpleNamespace(
        stop=lambda: None,
        send_velocity=lambda c: None,
        read_state=lambda: SimpleNamespace(pose=state["pose"]),
    )
    clock = SimClock()
    robot = SimpleNamespace(
        base=base,
        arms={},
        cameras={},
        read_observation=lambda: SimpleNamespace(joints={}),
        send_arm_command=lambda a, c: None,
    )
    estop = SimpleNamespace(trigger=lambda reason: None)
    session = SimpleNamespace(
        robot=robot,
        safety={},
        is_sim=True,
        extras={},
        clock=clock,
        base_safety=None,
        make_estop=lambda: estop,
    )
    nav = Navigator(base, planner, lambda: state["pose"], clock)
    if with_scan:
        angles = np.linspace(-np.pi, np.pi, 90, endpoint=False)
        nav.scan = lambda: (angles, np.full(90, 3.0))
    agent = SimpleNamespace(
        navigator=nav,
        session=session,
        localizer=None,
        battery=None,
        frames=None,
        manip=SimpleNamespace(robot=robot, holding={}),
        places={"home": Pose2D(0.0, 0.0, 0.0)},
        say=lambda s: None,
        emit=lambda *a, **k: None,
        log=[],
    )
    return session, agent


class AssembleTest(unittest.TestCase):
    def _assemble(self, profile: str, nav_cfg: dict, with_scan: bool = True, **opts):  # type: ignore[no-untyped-def]
        from emb_apps.assembly import AssemblyOptions, assemble

        session, agent = _fake_session(with_scan)
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            # 替身导航配置只含功能段（没有 map / places），schema 校验单独在 NavSchemaTest 覆盖
            opts.setdefault("validate_config", False)
            asm = assemble(session, {}, nav_cfg, ROOT / "configs", profile, AssemblyOptions(**opts))
        self.addCleanup(asm.close)
        return asm, {e["name"]: e for e in asm.manifest()}

    def test_every_profile_mounts_the_same_components(self) -> None:
        nav_cfg = {
            "local_planner": {"type": "rpp"},
            "velocity_smoother": {"max_accel": [0.5, 0.5, 1.5]},
            "collision_monitor": {
                "polygons": [{"name": "stop", "action": "stop", "box": [0.0, 0.45, -0.3, 0.3]}]
            },
            "path_check": {"period_s": 0.5},
        }
        seen = {}
        for profile in ("eval", "soak", "ros"):
            asm, m = self._assemble(profile, nav_cfg)
            seen[profile] = {k: v["enabled"] for k, v in m.items()}
            self.assertIsNotNone(asm.mission)
            self.assertIsNone(asm.service)
            for k in (
                "local_planner",
                "velocity_smoother",
                "collision_monitor",
                "path_check",
                "ssm",
                "safety_supervisor",
                "nav_quality.smooth",
                "nav_quality.recovery",
            ):
                self.assertTrue(m[k]["enabled"], (profile, k, m[k]))
            self.assertEqual(m["local_planner"]["source"], "nav.local_planner")
            self.assertEqual(m["velocity_smoother"]["source"], "nav.velocity_smoother")
            self.assertFalse(m["docking.v_marker"]["enabled"])  # 仿真默认关
        self.assertEqual(seen["eval"], seen["soak"])
        self.assertEqual(seen["eval"], seen["ros"])

    def test_threads_only_for_long_running_profiles(self) -> None:
        asm, _ = self._assemble("eval", {})
        self.assertIsNone(asm.heartbeat._th)  # 评测不起心跳线程
        self.assertIsNone(getattr(asm.agent, "heartbeat", None))
        asm, _ = self._assemble("ros", {})
        self.assertIsNotNone(asm.heartbeat._th)
        self.assertIs(asm.agent.heartbeat, asm.heartbeat)
        asm.close()
        self.assertFalse(asm.heartbeat._th.is_alive())

    def test_threads_override(self) -> None:
        """迭代 v37：eval profile 也可以强制启动心跳看门狗（真机上电验收）。"""
        asm, m = self._assemble("eval", {}, threads=True)
        self.assertIsNotNone(asm.heartbeat._th)
        self.assertIn("心跳超时", m["safety_supervisor"]["detail"])
        asm.close()
        asm2, m2 = self._assemble("ros", {}, threads=False)
        self.assertIsNone(asm2.heartbeat._th)
        self.assertIn("只做指令复核", m2["safety_supervisor"]["detail"])

    def test_defaults_and_switches(self) -> None:
        _, m = self._assemble("eval", {"ssm": False, "nav_quality": False}, supervisor=False)
        self.assertFalse(m["ssm"]["enabled"])
        self.assertFalse(m["nav_quality"]["enabled"])
        self.assertFalse(m["safety_supervisor"]["enabled"])
        self.assertFalse(m["local_planner"]["enabled"])  # 默认纯追踪
        self.assertFalse(m["collision_monitor"]["enabled"])  # 默认关
        self.assertEqual(m["global_planner"]["detail"], "grid")

    def test_degradation_without_lidar(self) -> None:
        _, m = self._assemble("eval", {"collision_monitor": {"polygons": []}}, with_scan=False)
        self.assertFalse(m["collision_monitor"]["enabled"])
        self.assertIn("降级", m["collision_monitor"]["detail"])
        self.assertFalse(m["ssm"]["enabled"])
        self.assertIn("降级", m["ssm"]["detail"])
        self.assertFalse(m["ft_sensors"]["enabled"])

    def test_imu_absent_is_reported(self) -> None:
        """第三轮 v1：没有 robot.imu 时清单写明"航向只用轮速"。"""
        _, m = self._assemble("eval", {})
        self.assertFalse(m["imu"]["enabled"])
        self.assertIn("未配置 robot.imu", m["imu"]["detail"])

    def test_imu_without_fused_localizer_is_degraded(self) -> None:
        """有 IMU 但没有激光定位器（替身 agent.localizer = None）→ 降级，陀螺仪没有接到任何地方。"""
        from emb_apps.assembly import AssemblyOptions, assemble
        from emb_hal.imu import SimImu

        session, agent = _fake_session()
        session.robot.imu = SimImu(lambda: 0.0)
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session, {}, {}, ROOT / "configs", "eval", AssemblyOptions(validate_config=False)
            )
        self.addCleanup(asm.close)
        m = {e["name"]: e for e in asm.manifest()}
        self.assertFalse(m["imu"]["enabled"])
        self.assertIn("降级", m["imu"]["detail"])

    def test_imu_wired_into_fused_localizer(self) -> None:
        from emb_apps.assembly import AssemblyOptions, assemble
        from emb_hal.imu import GyroYawIntegrator, SimImu

        session, agent = _fake_session()
        session.robot.imu = SimImu(lambda: 0.0)
        agent.localizer = SimpleNamespace(
            pose2d=lambda: Pose2D(0.0, 0.0, 0.0),
            set_pose=lambda p: None,
            corrections=[],
            last_score=1.0,
        )
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session, {}, {}, ROOT / "configs", "eval", AssemblyOptions(validate_config=False)
            )
        self.addCleanup(asm.close)
        m = {e["name"]: e for e in asm.manifest()}
        self.assertTrue(m["imu"]["enabled"])
        self.assertIsInstance(asm.gyro, GyroYawIntegrator)
        self.assertIs(asm.localizer._gyro, asm.gyro)

    def test_path_check_without_local_planner_is_degraded(self) -> None:
        _, m = self._assemble("eval", {"path_check": {"period_s": 0.5}})
        self.assertFalse(m["path_check"]["enabled"])
        self.assertIn("local_planner", m["path_check"]["detail"])

    def test_unknown_profile_rejected(self) -> None:
        from emb_apps.assembly import assemble

        session, _ = _fake_session()
        with self.assertRaises(ValueError):
            assemble(session, {}, {}, ROOT / "configs", "prod")

    def test_failure_stops_started_threads(self) -> None:
        from emb_apps.assembly import AssemblyOptions, assemble

        session, agent = _fake_session()
        started = []
        real = __import__(
            "emb_safety.supervisor_link", fromlist=["HeartbeatSender"]
        ).HeartbeatSender

        class Spy(real):  # type: ignore[misc, valid-type]
            def start(self) -> None:
                super().start()
                started.append(self)

        with (
            mock.patch("emb_apps.humanoid.build_agent", return_value=agent),
            mock.patch("emb_safety.supervisor_link.HeartbeatSender", Spy),
            self.assertRaises(ValueError),
        ):
            assemble(
                session,
                {},
                {"local_planner": {"type": "rpp"}, "global_planner": {"type": "bogus"}},
                ROOT / "configs",
                "ros",
                AssemblyOptions(validate_config=False),
            )
        self.assertEqual(len(started), 1)
        self.assertFalse(started[0]._th.is_alive())  # 装配失败：已启动的线程被停止


class ShutdownOrderTest(unittest.TestCase):
    """迭代 v45：停机顺序——底盘先停，再急停锁存，再停线程；底盘 stop 抛错也要继续后面的步骤。"""

    def _asm(self):  # type: ignore[no-untyped-def]
        from emb_apps.assembly import AssemblyOptions, assemble

        session, agent = _fake_session()
        calls: list[str] = []
        session.robot.base.stop = lambda: calls.append("base.stop")
        estop = SimpleNamespace(trigger=lambda why: calls.append(f"estop:{why}"))
        session.make_estop = lambda: estop
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session, {}, {}, ROOT / "configs", "ros", AssemblyOptions(validate_config=False)
            )
        asm._closers.append(lambda: calls.append("close"))
        return asm, calls

    def test_order(self) -> None:
        asm, calls = self._asm()
        done = asm.shutdown("test")
        self.assertEqual(calls[:2], ["base.stop", "estop:test"])
        self.assertIn("close", calls)
        self.assertEqual(done, ["base_stop", "estop", "threads_stopped"])
        self.assertFalse(asm.heartbeat._th.is_alive())

    def test_base_stop_failure_continues(self) -> None:
        asm, calls = self._asm()

        def boom() -> None:
            raise RuntimeError("bus")

        asm.session.robot.base.stop = boom
        done = asm.shutdown()
        self.assertTrue(done[0].startswith("base_stop_failed"))
        self.assertIn("estop", done)
        self.assertIn("close", calls)


class SupervisorStatusTest(unittest.TestCase):
    """迭代 v24：监督状态查询。"""

    def _asm(self, **opts):  # type: ignore[no-untyped-def]
        from emb_apps.assembly import AssemblyOptions, assemble

        session, agent = _fake_session()
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session,
                {},
                {},
                ROOT / "configs",
                "eval",
                AssemblyOptions(validate_config=False, **opts),
            )
        self.addCleanup(asm.close)
        return asm

    def test_in_process(self) -> None:
        asm = self._asm()
        s = asm.supervisor_status()
        self.assertEqual(s["mode"], "in_process")
        self.assertFalse(s["latched"])
        self.assertIsNone(s["heartbeat_age_s"])  # eval：没有心跳线程
        asm.supervisor.trip("joint_upper")
        s = asm.supervisor_status()
        self.assertTrue(s["latched"])
        self.assertEqual(s["reasons"], ["joint_upper"])

    def test_off(self) -> None:
        self.assertEqual(self._asm(supervisor=False).supervisor_status(), {"mode": "off"})


class HardwareLimitTest(unittest.TestCase):
    """迭代 v50：导航限速超过硬件整机限值 → 装配拒绝；清单记录硬件版本。"""

    def test_hardware_entry_and_limit(self) -> None:
        from emb_apps.assembly import AssemblyOptions, assemble
        from emb_core.errors import ConfigError

        session, agent = _fake_session()
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session, {}, {}, ROOT / "configs", "eval", AssemblyOptions(validate_config=False)
            )
        self.addCleanup(asm.close)
        m = {e["name"]: e for e in asm.manifest()}
        self.assertTrue(m["hardware"]["enabled"])
        self.assertIn("rev A1", m["hardware"]["detail"])
        session2, agent2 = _fake_session()
        with (
            mock.patch("emb_apps.humanoid.build_agent", return_value=agent2),
            self.assertRaises(ConfigError),
        ):
            assemble(
                session2,
                {},
                {"follower": {"max_linear_m_s": 2.0}},
                ROOT / "configs",
                "eval",
                AssemblyOptions(validate_config=False),
            )

    def test_check_can_be_disabled(self) -> None:
        from emb_apps.assembly import AssemblyOptions, assemble

        session, agent = _fake_session()
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session,
                {},
                {"follower": {"max_linear_m_s": 2.0}},
                ROOT / "configs",
                "eval",
                AssemblyOptions(validate_config=False, check_hardware=False),
            )
        self.addCleanup(asm.close)
        self.assertFalse({e["name"]: e for e in asm.manifest()}["hardware"]["enabled"])


class FingerprintTest(unittest.TestCase):
    """迭代 v22：指纹对开关 / 来源 / 参数敏感，对顺序与遥测路径不敏感。"""

    def test_fingerprint(self) -> None:
        from emb_apps.assembly import manifest_fingerprint

        m = [
            {"name": "ssm", "enabled": True, "source": "默认", "detail": ""},
            {"name": "telemetry", "enabled": True, "source": "选项", "detail": "outputs/a.jsonl"},
        ]
        fp = manifest_fingerprint(m)
        self.assertEqual(len(fp), 12)
        self.assertEqual(fp, manifest_fingerprint(list(reversed(m))))
        self.assertEqual(fp, manifest_fingerprint([m[0], {**m[1], "detail": "outputs/b.jsonl"}]))
        self.assertNotEqual(fp, manifest_fingerprint([{**m[0], "enabled": False}, m[1]]))
        self.assertNotEqual(fp, manifest_fingerprint([{**m[0], "detail": "mppi"}, m[1]]))


class DriftTest(unittest.TestCase):
    """迭代 v8：装配后挂载点被改掉 → drift() 与健康检查能发现。"""

    def test_drift_detected_and_reported(self) -> None:
        from emb_apps.assembly import AssemblyOptions, assemble

        session, agent = _fake_session()
        nav_cfg = {
            "collision_monitor": {
                "polygons": [{"name": "stop", "action": "stop", "box": [0.0, 0.45, -0.3, 0.3]}]
            }
        }
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session,
                {},
                nav_cfg,
                ROOT / "configs",
                "eval",
                AssemblyOptions(validate_config=False),
            )
        self.addCleanup(asm.close)
        self.assertEqual(asm.drift(), {})
        self.assertEqual(asm.health_check(), [])
        agent.navigator.cmd_filters.clear()  # 有人把碰撞监控摘掉了
        d = asm.drift()
        self.assertIn("cmd_filters", d)
        self.assertEqual(d["cmd_filters"][1], "")
        (issue,) = asm.health_check()
        self.assertEqual(issue.severity, "warning")
        self.assertIn("cmd_filters", issue.message)

    def test_imu_consecutive_errors_warn(self) -> None:
        """迭代 v15：陀螺仪连续读失败 → 健康告警 imu（E-DEV-007）。"""
        from emb_apps.assembly import IMU_ERROR_WARN, AssemblyOptions, assemble

        session, agent = _fake_session()
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session, {}, {}, ROOT / "configs", "eval", AssemblyOptions(validate_config=False)
            )
        self.addCleanup(asm.close)
        asm.gyro = SimpleNamespace(consecutive_errors=IMU_ERROR_WARN, last_error="TimeoutError")
        issues = [i for i in asm.health_check() if i.source == "imu"]
        self.assertEqual(len(issues), 1)
        self.assertIn("航向已回退轮速", issues[0].message)
        asm.gyro.consecutive_errors = 0
        self.assertEqual([i for i in asm.health_check() if i.source == "imu"], [])


class ConfigChangedTest(unittest.TestCase):
    """迭代 v48：导航配置文件启动后被改 → 健康告警（不热加载）。"""

    def test_config_changed_warns(self) -> None:
        import shutil
        import tempfile

        from emb_apps.assembly import AssemblyOptions, assemble

        tmp = Path(
            tempfile.mkdtemp(dir=str(ROOT / "outputs"))
            if (ROOT / "outputs").is_dir()
            else tempfile.mkdtemp()
        )
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        (tmp / "nav").mkdir()
        (tmp / "nav" / "base.yaml").write_text("map: {}\n", encoding="utf-8")
        (tmp / "nav" / "child.yaml").write_text("extends: base\nssm: {}\n", encoding="utf-8")
        session, agent = _fake_session()
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session, {"nav": "child"}, {}, tmp, "eval", AssemblyOptions(validate_config=False)
            )
        self.addCleanup(asm.close)
        self.assertEqual(len(asm.config_hashes), 2)
        self.assertEqual([i for i in asm.health_check() if i.source == "config"], [])
        (tmp / "nav" / "base.yaml").write_text("map: {}\nssm: false\n", encoding="utf-8")
        (issue,) = [i for i in asm.health_check() if i.source == "config"]
        self.assertIn("base.yaml", issue.message)


class ServiceProfileTest(unittest.TestCase):
    """service profile：RobotService + 产品层挂载，清单写进服务对象（/status.assembly），close() 停掉服务。"""

    def test_service_profile_mounts_service_and_manifest(self) -> None:
        import tempfile

        from emb_apps.assembly import AssemblyOptions, assemble

        session, agent = _fake_session()
        session.estop_listeners = []
        session.make_estop = lambda: SimpleNamespace(
            trigger=lambda why: None, on_trigger=session.estop_listeners.append
        )
        agent.manip.stow = lambda: None
        tmp = (
            tempfile.mkdtemp(dir=str(ROOT / "outputs"))
            if (ROOT / "outputs").is_dir()
            else tempfile.mkdtemp()
        )
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        cfg = {"product": {"data_dir": tmp}}
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session,
                cfg,
                {},
                ROOT / "configs",
                "service",
                AssemblyOptions(
                    validate_config=False,
                    supervisor=False,
                    data_dir=Path(tmp),
                    telemetry=Path(tmp) / "t.jsonl",
                    reset_to_home=False,
                ),
            )
        self.addCleanup(asm.close)
        self.assertIsNotNone(asm.service)
        m = {e["name"]: e for e in asm.manifest()}
        self.assertTrue(m["robot_service"]["enabled"])
        self.assertFalse(m["building_gateway"]["enabled"])
        self.assertIn("未配置多楼层", m["building_gateway"]["detail"])
        self.assertEqual(asm.service.assembly_manifest, asm.manifest())
        self.assertEqual(asm.service.effective_config["profile"], "service")
        self.assertIn("assembly", asm.service.status())
        self.assertIn(asm.health_check, asm.service.health.checks)  # 迭代 v8：漂移检查接进健康监控
        caps = {c["id"]: c for c in asm.service.status()["capabilities"]}  # 迭代 v67
        self.assertFalse(caps["wipe"]["available"])  # 替身没有力传感器
        self.assertIn("ft_sensors", caps["wipe"]["missing"])
        self.assertEqual(asm.service.status()["assembly_drift"], {})  # 迭代 v17
        agent.navigator.speed_hooks.clear()
        self.assertIn("speed_hooks", asm.service.status()["assembly_drift"])


class NavSchemaTest(unittest.TestCase):
    """P1-1：仓库里的每份导航配置都能通过 schema；拼错键名直接报错。"""

    def test_repo_nav_configs_valid(self) -> None:
        from emb_core.config import load_nav, load_yaml
        from emb_core.schema import check_nav

        files = sorted((ROOT / "configs" / "nav").glob("*.yaml"))
        self.assertTrue(files)
        for f in files:
            raw = load_yaml(f)
            if "places" not in raw and "extends" not in raw:
                continue  # 路线图等非导航主配置
            with self.subTest(f.name):
                check_nav(load_nav(ROOT / "configs", f.stem), f.name)

    def test_staged_real_configs_chain(self) -> None:
        """P1-3：三档逐级只新增少数变量；每档引用的 experiment 存在。"""
        from emb_core.config import load_nav, load_yaml

        root = ROOT / "configs"
        b, n, f = (load_nav(root, f"home_real_{s}") for s in ("bringup", "nav", "full"))
        self.assertNotIn("local_planner", b)
        self.assertTrue(b["collision_monitor"] and b["velocity_smoother"])
        self.assertEqual(n["local_planner"]["type"], "rpp")
        self.assertEqual(f["local_planner"]["type"], "rpp")  # 深度合并：full 只加 voxel
        self.assertTrue(f["local_planner"]["voxel"])
        self.assertEqual(f["manipulation"]["arm_timing"], "topp")
        self.assertEqual(b["places"], load_nav(root, "home_real")["places"])
        for s in ("bringup", "nav", "full"):
            self.assertEqual(
                load_yaml(root / "experiment" / f"humanoid_real_{s}.yaml")["nav"], f"home_real_{s}"
            )

    def test_extends_cycle_rejected(self) -> None:
        from emb_core.config import load_nav
        from emb_core.errors import ConfigError

        d = ROOT / "outputs" / "_nav_cycle_test"
        (d / "nav").mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        (d / "nav" / "a.yaml").write_text("extends: b\n", encoding="utf-8")
        (d / "nav" / "b.yaml").write_text("extends: a\n", encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_nav(d, "a")

    def test_reference_full_covers_every_schema_section(self) -> None:
        """迭代 v35：NAV schema 的每个顶层段都出现在参考配置里（新增段时忘了写示例 → 失败）。"""
        from emb_core.config import load_nav
        from emb_core.schema import NAV

        # 豁免：floors 需要每层一张地图文件，参考配置里放不了（示例见 emb_mapping.floors 文档）
        exempt = {"floors"}
        ref = load_nav(ROOT / "configs", "reference_full")
        missing = sorted(k for k in NAV["properties"] if k not in ref and k not in exempt)
        self.assertEqual(
            missing, [], f"参考配置 configs/nav/reference_full.yaml 缺少这些段：{missing}"
        )

    def test_reference_full_mounts_every_section(self) -> None:
        """P1-2：参考配置里的每个功能段都能被装配（替身设备，不启动仿真）。"""
        from emb_apps.assembly import AssemblyOptions, assemble
        from emb_core.config import load_nav

        nav_cfg = load_nav(ROOT / "configs", "reference_full")
        session, agent = _fake_session()
        with mock.patch("emb_apps.humanoid.build_agent", return_value=agent):
            asm = assemble(
                session,
                {"nav": "reference_full"},
                nav_cfg,
                ROOT / "configs",
                "eval",
                AssemblyOptions(),
            )
        self.addCleanup(asm.close)
        m = {e["name"]: e for e in asm.manifest()}
        for k in (
            "local_planner",
            "velocity_smoother",
            "collision_monitor",
            "path_check",
            "ssm",
            "nav_quality.smooth",
            "nav_quality.recovery",
            "awareness.people",
            "manipulation.trajectory_tolerance",
        ):
            self.assertTrue(m[k]["enabled"], (k, m[k]))

    def test_typo_is_rejected(self) -> None:
        from emb_core.errors import ConfigError
        from emb_core.schema import check_nav

        base = {"map": {"pgm": "maps/x.yaml"}, "places": {"home": {"x_m": 0.0, "y_m": 0.0}}}
        check_nav(base)
        with self.assertRaises(ConfigError) as cm:
            check_nav({**base, "local_planer": {"type": "mppi"}})
        self.assertIn("local_planer: 未知字段", str(cm.exception))
        with self.assertRaises(ConfigError):
            check_nav({**base, "local_planner": {"type": "mpc"}})
        with self.assertRaises(ConfigError):
            check_nav({**base, "manipulation": {"arm_timming": "topp"}})

    def test_schema_version(self) -> None:
        """迭代 v23：更新的版本直接拒绝；旧版本出错时附迁移提示；缺省视为当前版本。"""
        from emb_core.errors import ConfigError
        from emb_core.schema import NAV_SCHEMA_VERSION, check_nav

        base = {"map": {"pgm": "maps/x.yaml"}, "places": {"home": {"x_m": 0.0, "y_m": 0.0}}}
        check_nav(base)
        check_nav({**base, "schema_version": NAV_SCHEMA_VERSION})
        with self.assertRaises(ConfigError) as cm:
            check_nav({**base, "schema_version": NAV_SCHEMA_VERSION + 1})
        self.assertIn("更新的软件版本", str(cm.exception))
        with self.assertRaises(ConfigError) as cm:
            check_nav({**base, "schema_version": 1, "local_planer": {}})
        self.assertIn("旧版配置", str(cm.exception))

    def test_assemble_validates_by_default(self) -> None:
        from emb_apps.assembly import assemble
        from emb_core.errors import ConfigError

        session, agent = _fake_session()
        with (
            mock.patch("emb_apps.humanoid.build_agent", return_value=agent),
            self.assertRaises(ConfigError),
        ):
            assemble(
                session,
                {"nav": "t"},
                {"map": {}, "places": {"home": {"x_m": 0, "y_m": 0}}, "ssn": {}},
                ROOT / "configs",
                "eval",
            )


if __name__ == "__main__":
    unittest.main()
