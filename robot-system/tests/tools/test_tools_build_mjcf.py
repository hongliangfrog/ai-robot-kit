"""tools/build_mjcf_scene.py 单元测试：用合成的小场景 JSON，不依赖 Blender。

生成部分只需标准库 + numpy + PyYAML；装了 MuJoCo 时再验证生成的 MJCF 能加载、qpos 长度一致。
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import build_mjcf_scene as bms

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


def _obj(name: str, center: list[float], half: list[float], **kw: object) -> dict[str, object]:
    d: dict[str, object] = {
        "name": name,
        "collection": kw.pop("collection", "Furniture"),
        "shape": kw.pop("shape", "box"),
        "center": center,
        "half_extents": half,
        "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "rgba": [0.5, 0.5, 0.5, 1.0],
        "parent": None,
    }
    d.update(kw)
    return d


SCENE = {
    "schema_version": bms.SCHEMA_VERSION,
    "source": "synthetic",
    "unit": "m",
    "up_axis": "Z",
    "objects": [
        _obj("Floor", [0.0, 0.0, 0.0], [5.0, 5.0, 0.0001], collection="Structure"),
        _obj("Table_Top", [0.0, 0.0, 0.72], [0.5, 0.4, 0.015]),
        _obj("Far_Sofa", [20.0, 0.0, 0.4], [1.0, 0.4, 0.4]),  # 超出可见半径 → 丢弃
        _obj("Mid_Shelf", [3.0, 0.0, 1.0], [0.3, 0.2, 1.0]),  # 可见不碰撞
        _obj("Curtain_A", [0.8, 0.0, 1.2], [0.01, 0.6, 1.0]),  # 前缀 → 只可见
        _obj("Tiny_Pen", [0.1, 0.1, 0.74], [0.002, 0.07, 0.002]),  # 碎件但长 > 5 cm → 保留
        _obj("Dust", [0.1, 0.1, 0.74], [0.002, 0.002, 0.002]),  # 碎件 → 丢弃
        _obj("Lamp_Shade", [0.0, 0.3, 1.5], [0.1, 0.1, 0.1], shape="cylinder"),
        _obj("Ball", [0.3, -0.3, 0.8], [0.05, 0.05, 0.05], shape="sphere"),
        _obj("DT_Cup", [0.0, 0.1, 0.78], [0.04, 0.04, 0.05]),  # remove_objects
    ],
    "cameras": [
        {
            "name": "Cam_A",
            "pos": [2.0, 2.0, 1.5],
            "quat_wxyz": [1, 0, 0, 0],
            "fovy_deg": 60.0,
            "type": "PERSP",
        },
        {
            "name": "Cam_O",
            "pos": [0, 0, 3],
            "quat_wxyz": [1, 0, 0, 0],
            "fovy_deg": 60.0,
            "type": "ORTHO",
        },
    ],
    "lights": [
        {
            "name": f"L{i}",
            "type": "POINT",
            "pos": [0, 0, 2.5],
            "dir": [0, 0, -1],
            "energy_w": 100.0 * (i + 1),
            "color": [1, 1, 1],
        }
        for i in range(4)
    ],
}

CFG = {
    "source": "scene.json",
    "output": "out.xml",
    "robot": str(ROOT / "assets" / "robots" / "so101" / "so101_approx.xml"),
    "model_name": "unit_scene",
    "workspace": {
        "center_xy_m": [0.0, 0.0],
        "collide_radius_m": 1.5,
        "visual_radius_m": 6.0,
        "min_half_extent_m": 0.006,
    },
    "drop_collections": ["Ceiling"],
    "drop_prefixes": [],
    "visual_only_prefixes": ["Curtain_"],
    "remove_objects": ["DT_Cup"],
    "robot_base": {"pos_m": [0.45, 0.0, 0.735], "yaw_deg": 180},
    "objects": {
        "cube": {
            "geom": "box",
            "half_extents_m": [0.015, 0.015, 0.015],
            "pos_m": [0.25, 0.0, 0.75],
            "mass_kg": 0.03,
        },
        "bowl": {
            "geom": "tray",
            "half_extents_m": [0.045, 0.045, 0.02],
            "wall_m": 0.004,
            "pos_m": [0.2, 0.15, 0.755],
            "mass_kg": 0.12,
        },
    },
    "cameras": {
        "head_cam": {"pos_m": [0.8, 0.0, 1.2], "lookat_m": [0.2, 0.0, 0.73], "fovy_deg": 60},
        "scene_cam": {"from_blender": "Cam_A"},
        "ortho_cam": {"from_blender": "Cam_O"},  # 正交相机不支持 → 跳过
    },
    "max_lights": 2,
    "keyframe": {
        "name": "home",
        "arm_qpos": [0.0, -0.6, 1.2, 0.9, 0.0, 1.0],
        "extra_qpos": [0.022, 0.022],
    },
}


class GeometryHelpersTest(unittest.TestCase):
    def test_yaw_quat(self) -> None:
        np.testing.assert_allclose(bms.yaw_quat(180.0), [0.0, 0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(bms.yaw_quat(0.0), [1.0, 0.0, 0.0, 0.0], atol=1e-12)

    def test_mat_to_quat_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            w, x, y, z = q
            R = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            got = np.array(bms.mat_to_quat(R))
            self.assertAlmostEqual(abs(float(got @ q)), 1.0, places=9)

    def test_lookat_points_camera_minus_z(self) -> None:
        w, x, y, z = bms.lookat_quat([1.0, 0.0, 1.0], [0.0, 0.0, 0.0])
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        forward = -R[:, 2]
        np.testing.assert_allclose(forward, np.array([-1.0, 0.0, -1.0]) / math.sqrt(2), atol=1e-9)
        self.assertGreater(R[2, 1], 0.0)  # 相机上方朝世界 +Z

    def test_fmt(self) -> None:
        self.assertEqual(bms.fmt([1.0, 1e-12, -0.5]), "1 0 -0.5")


class ClassifyTest(unittest.TestCase):
    def roles(self) -> dict[str, str]:
        return {str(o["name"]): bms.classify(o, CFG) for o in SCENE["objects"]}  # type: ignore[union-attr]

    def test_roles(self) -> None:
        r = self.roles()
        self.assertEqual(r["Floor"], "collide")  # 大物体按包围盒最近距离判断
        self.assertEqual(r["Table_Top"], "collide")
        self.assertEqual(r["Far_Sofa"], "drop")
        self.assertEqual(r["Mid_Shelf"], "visual")
        self.assertEqual(r["Curtain_A"], "visual")
        self.assertEqual(r["Tiny_Pen"], "collide")
        self.assertEqual(r["Dust"], "drop")
        self.assertEqual(r["DT_Cup"], "drop")


class BuildTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "scene.json").write_text(json.dumps(SCENE), encoding="utf-8")
        self.tree, self.stats = bms.build(CFG, d)
        self.root = self.tree.getroot()
        self.path = d / "out.xml"
        self.path.write_text(ET.tostring(self.root, encoding="unicode"), encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_stats(self) -> None:
        self.assertEqual(self.stats["drop"], 3)
        self.assertEqual(self.stats["visual"], 2)
        self.assertEqual(self.stats["collide"], 5)
        self.assertEqual(self.stats["objects"], ["cube", "bowl"])
        self.assertEqual(self.stats["cameras"], ["head_cam", "scene_cam"])
        self.assertEqual(self.stats["lights"], 2)
        self.assertEqual(self.stats["qpos_len"], 6 + 2 + 7 + 7)

    def test_structure(self) -> None:
        wb = self.root.find("worldbody")
        assert wb is not None
        mount = wb.find("body[@name='robot_mount']")
        assert mount is not None
        self.assertIsNotNone(mount.find("body[@name='base']"))
        for name in ("cube", "bowl"):
            body = wb.find(f"body[@name='{name}']")
            assert body is not None
            self.assertIsNotNone(body.find("freejoint"))
        self.assertEqual(len(wb.findall("body[@name='bowl']/geom")), 5)
        self.assertIsNotNone(self.root.find("actuator"))
        self.assertIsNotNone(self.root.find("equality"))
        # 最强的两盏灯
        names = [lt.get("name") for lt in wb.findall("light")]
        self.assertEqual(names, ["l0_L3", "l1_L2"])
        # 只可见几何不参与碰撞
        curtain = [g for g in wb.findall("geom") if "Curtain_A" in (g.get("name") or "")]
        self.assertEqual(curtain[0].get("contype"), "0")
        # 形状映射
        ball = [g for g in wb.findall("geom") if "Ball" in (g.get("name") or "")][0]
        self.assertEqual(ball.get("type"), "sphere")
        lamp = [g for g in wb.findall("geom") if "Lamp_Shade" in (g.get("name") or "")][0]
        self.assertEqual(lamp.get("type"), "cylinder")

    @unittest.skipUnless(HAS_MUJOCO, "未安装 mujoco")
    def test_loads_in_mujoco(self) -> None:
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(self.path))
        self.assertEqual(m.nq, self.stats["qpos_len"])
        self.assertEqual(m.nkey, 1)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        base = m.body("base").id
        np.testing.assert_allclose(d.xpos[base], [0.45, 0.0, 0.735], atol=1e-9)
        np.testing.assert_allclose(d.xmat[base].reshape(3, 3)[:, 0], [-1.0, 0.0, 0.0], atol=1e-9)
        cube = m.body("cube").id
        np.testing.assert_allclose(d.xpos[cube], [0.25, 0.0, 0.75], atol=1e-9)


@unittest.skipUnless(HAS_MUJOCO, "未安装 mujoco")
class CommittedSceneTest(unittest.TestCase):
    """仓库里提交的客餐厅 MJCF 与生成配置一致（改了配置却忘了重新生成时会失败）。"""

    def test_living_room_consistent(self) -> None:
        import mujoco
        import yaml

        cfg_path = ROOT / "configs" / "scenes" / "living_room_dining.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        xml = (cfg_path.parent / cfg["output"]).resolve()
        m = mujoco.MjModel.from_xml_path(str(xml))
        kf = cfg["keyframe"]
        self.assertEqual(
            m.nq, len(kf["arm_qpos"]) + len(kf.get("extra_qpos", [])) + 7 * len(cfg["objects"])
        )
        for cam in ("head_cam", "scene_cam", "wrist_cam"):
            self.assertGreaterEqual(m.camera(cam).id, 0)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key(kf["name"]).id)
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(d.xpos[m.body("base").id], cfg["robot_base"]["pos_m"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
