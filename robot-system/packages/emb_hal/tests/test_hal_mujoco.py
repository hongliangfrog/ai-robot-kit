"""MuJoCo 适配器契约测试（未安装 MuJoCo 时跳过）。

使用仓库内的桌面场景 `assets/scenes/tabletop_pick_place.xml`（加载快、无 Blender 依赖）。
相机渲染需要 OpenGL 上下文（MUJOCO_GL=egl / osmesa）；拿不到上下文时只跳过渲染用例。
"""

from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
ROOT = Path(__file__).resolve().parents[3]
TABLETOP = ROOT / "assets" / "scenes" / "tabletop_pick_place.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


@unittest.skipUnless(HAS_MUJOCO, "未安装 mujoco")
class MujocoArmTest(unittest.TestCase):
    def setUp(self) -> None:
        from emb_core.clock import SimClock
        from emb_hal.mujoco import MujocoArm

        self.clock = SimClock()
        self.arm = MujocoArm(str(TABLETOP), JOINTS, clock=self.clock)

    def test_requires_connect(self) -> None:
        from emb_core.errors import DeviceNotConnectedError

        with self.assertRaises(DeviceNotConnectedError):
            self.arm.read_state()

    def test_position_tracking(self) -> None:
        from emb_core.types import JointCommand

        self.arm.connect()
        target = np.array([0.5, -0.3, 0.5, 0.2, 0.2, 0.5])  # TCP 在桌面上方 9 cm，不与桌面接触
        self.arm.send_command(JointCommand(position_rad=target))
        self.clock.advance_s(2.0)
        s = self.arm.read_state()
        self.assertEqual(s.names, tuple(JOINTS))
        self.assertAlmostEqual(s.stamp_s, 2.0, places=6)
        np.testing.assert_allclose(s.position_rad, target, atol=0.03)
        self.assertLess(float(np.max(np.abs(s.velocity_rad_s))), 0.05)

    def test_command_dimension_checked(self) -> None:
        from emb_core.errors import ValidationError
        from emb_core.types import JointCommand

        self.arm.connect()
        with self.assertRaises(ValidationError):
            self.arm.send_command(JointCommand(position_rad=np.zeros(3)))

    def test_unknown_joint(self) -> None:
        from emb_core.clock import SimClock
        from emb_core.errors import ConfigError
        from emb_hal.mujoco import MujocoArm

        with self.assertRaises(ConfigError):
            MujocoArm(str(TABLETOP), ["no_such_joint"], clock=SimClock()).connect()

    def test_requires_sim_clock(self) -> None:
        from emb_core.clock import MonotonicClock
        from emb_core.errors import ConfigError
        from emb_hal.mujoco import MujocoArm

        with self.assertRaises(ConfigError):
            MujocoArm(str(TABLETOP), JOINTS, clock=MonotonicClock()).connect()  # type: ignore[arg-type]

    def test_gripper_fingers_follow(self) -> None:
        """两指滑块由 equality 约束跟随单维 gripper：finger = 0.022 m/rad × gripper。"""
        from emb_core.types import JointCommand

        self.arm.connect()
        sim = self.arm._require()
        m, d = sim.model, sim.data
        for g in (1.0, 0.3):
            self.arm.send_command(
                JointCommand(position_rad=np.array([0.5, -0.3, 0.5, 0.2, 0.2, g]))
            )
            self.clock.advance_s(1.5)
            self.arm.read_state()
            for f in ("finger_left", "finger_right"):
                q = float(d.qpos[m.joint(f).qposadr[0]])
                self.assertAlmostEqual(q, 0.022 * g, delta=1e-3)


@unittest.skipUnless(HAS_MUJOCO, "未安装 mujoco")
class MujocoSceneTest(unittest.TestCase):
    def _scene(self, **kw: object):  # type: ignore[no-untyped-def]
        from emb_core.clock import SimClock
        from emb_hal.mujoco import MujocoScene, SimCache, _get_sim

        sim = _get_sim(TABLETOP, SimClock(), SimCache({}, {}))
        return MujocoScene(sim, ["cube", "bowl"], base_body="base", keyframe="home", **kw)  # type: ignore[arg-type]

    def test_object_pose_roundtrip(self) -> None:
        sc = self._scene()
        sc.reset()
        T = np.eye(4)
        T[:3, 3] = [0.25, 0.05, 0.015]
        c, s = math.cos(0.4), math.sin(0.4)
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        sc.set_object_pose("cube", T)
        np.testing.assert_allclose(sc.object_pose("cube"), T, atol=1e-9)

    def test_keyframe_reset_and_determinism(self) -> None:
        sc = self._scene(spawn_jitter_m=0.02, friction_range=[0.6, 1.2], light_jitter=0.2)
        sc.reset(seed=7)
        a = sc.object_pose("cube")
        sc.reset(seed=8)
        b = sc.object_pose("cube")
        sc.reset(seed=7)
        c = sc.object_pose("cube")
        np.testing.assert_allclose(a, c, atol=1e-12)
        self.assertGreater(float(np.linalg.norm(a[:2, 3] - b[:2, 3])), 1e-6)
        sc.reset()
        np.testing.assert_allclose(sc.object_pose("cube")[:3, 3], [0.22, 0.0, 0.015], atol=1e-9)

    def test_base_frame_identity_in_tabletop(self) -> None:
        sc = self._scene()
        np.testing.assert_allclose(sc.T_world_base("main"), np.eye(4), atol=1e-9)

    def test_missing_object(self) -> None:
        from emb_core.clock import SimClock
        from emb_core.errors import ConfigError
        from emb_hal.mujoco import MujocoScene, SimCache, _get_sim

        sim = _get_sim(TABLETOP, SimClock(), SimCache({}, {}))
        with self.assertRaises(ConfigError):
            MujocoScene(sim, ["ghost"])

    def test_chain_matches_mjcf_tcp(self) -> None:
        """运动学链 sim_so101 的正运动学与 MJCF 中 tcp site 一致（专家依赖这一点）。"""
        import mujoco

        from emb_core.clock import SimClock
        from emb_core.kinematics import KinematicChain
        from emb_hal.mujoco import SimCache, _get_sim

        chain = KinematicChain.from_yaml(ROOT / "configs" / "robot" / "chains" / "sim_so101.yaml")
        sim = _get_sim(TABLETOP, SimClock(), SimCache({}, {}))
        m, d = sim.model, sim.data
        rng = np.random.default_rng(0)
        site = m.site("tcp").id
        for _ in range(5):
            q = rng.uniform(-1.0, 1.0, size=5)
            for name, v in zip(JOINTS[:5], q, strict=True):
                d.qpos[m.joint(name).qposadr[0]] = v
            mujoco.mj_kinematics(m, d)
            np.testing.assert_allclose(d.site_xpos[site], chain.tcp_position_m(q), atol=1e-9)


@unittest.skipUnless(HAS_MUJOCO, "未安装 mujoco")
class MujocoCameraTest(unittest.TestCase):
    def test_intrinsics_from_fovy(self) -> None:
        import mujoco

        from emb_hal.mujoco import camera_intrinsics

        m = mujoco.MjModel.from_xml_path(str(TABLETOP))
        k = camera_intrinsics(m, "head_cam", 320, 240)
        self.assertAlmostEqual(k.fy, 120.0 / math.tan(math.radians(30.0)), places=6)
        self.assertEqual((k.cx, k.cy), (160.0, 120.0))

    def test_render(self) -> None:
        from emb_core.clock import SimClock
        from emb_hal.mujoco import MujocoCamera

        cam = MujocoCamera(
            str(TABLETOP), "head_cam", width=64, height=48, with_depth=True, clock=SimClock()
        )
        try:
            cam.connect()
        except Exception as exc:  # 无 OpenGL 上下文（CI 无显卡且未设 MUJOCO_GL）
            self.skipTest(f"无法创建渲染上下文：{exc}")
        try:
            f = cam.read()
            self.assertEqual(f.color.shape, (48, 64, 3))
            self.assertEqual(f.color.dtype, np.uint8)
            self.assertGreater(int(f.color.std()), 0)
            assert f.depth_m is not None
            self.assertEqual(f.depth_m.shape, (48, 64))
            self.assertTrue(np.all(f.depth_m > 0))
            self.assertIsNotNone(f.intrinsics)
        finally:
            cam.disconnect()


if __name__ == "__main__":
    unittest.main()
