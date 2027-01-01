"""平台缺口 G1 / G2 / G4：URDF 解析、坐标变换树、实时周期循环。"""

from __future__ import annotations

import math
import unittest

import numpy as np

URDF = """<?xml version="1.0"?>
<robot name="t">
  <link name="base_link"/><link name="arm_base"/><link name="l1"/><link name="l2"/><link name="tcp"/>
  <link name="cam"/>
  <joint name="mount" type="fixed"><parent link="base_link"/><child link="arm_base"/>
    <origin xyz="0.1 0 0.3" rpy="0 0 0"/></joint>
  <joint name="j1" type="revolute"><parent link="arm_base"/><child link="l1"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 0 1"/><limit lower="-1.5" upper="1.5" velocity="2" effort="3"/></joint>
  <joint name="j2" type="continuous"><parent link="l1"/><child link="l2"/>
    <origin xyz="0.2 0 0"/><axis xyz="0 1 0"/></joint>
  <joint name="tip" type="fixed"><parent link="l2"/><child link="tcp"/><origin xyz="0.15 0 0"/></joint>
  <joint name="cam_mount" type="fixed"><parent link="base_link"/><child link="cam"/>
    <origin xyz="0 0 1.0" rpy="0 0.5 0"/></joint>
</robot>"""


class UrdfTest(unittest.TestCase):
    def test_chain_limits_fixed(self) -> None:
        from emb_core.urdf import UrdfModel

        m = UrdfModel.from_string(URDF)
        self.assertEqual(m.root, "base_link")
        ch = m.chain("base_link", "tcp")
        self.assertEqual(ch.joint_names, ("j1", "j2"))
        p = ch.tcp_position_m([0.0, 0.0])
        self.assertTrue(np.allclose(p, [0.1 + 0.2 + 0.15, 0.0, 0.35]))  # 固定关节并入 origin / tool
        p = ch.tcp_position_m([math.pi / 2, 0.0])
        self.assertTrue(np.allclose(p, [0.1, 0.35, 0.35]))
        lo, hi = m.limits(ch.joint_names)
        self.assertEqual((lo[0], hi[0]), (-1.5, 1.5))
        self.assertLess(lo[1], -1e6)  # continuous
        T = m.fixed_transform("base_link", "cam")
        self.assertAlmostEqual(float(T.translation_m[2]), 1.0)

    def test_rejects_entities_and_bad_tree(self) -> None:
        from emb_core.errors import ConfigError
        from emb_core.urdf import UrdfModel

        with self.assertRaises(ConfigError):
            UrdfModel.from_string('<!DOCTYPE r [<!ENTITY a "x">]><robot name="r"/>')
        bad = URDF.replace('<child link="cam"/>', '<child link="tcp"/>')
        with self.assertRaises(ConfigError):
            UrdfModel.from_string(bad)  # tcp 两个父关节
        with self.assertRaises(ConfigError):
            UrdfModel.from_string(URDF).chain("tcp", "base_link")  # 方向反了


class TfTreeTest(unittest.TestCase):
    def test_lookup_interpolation_and_errors(self) -> None:
        from emb_core.geometry import Transform
        from emb_core.tf import TfTree

        tf = TfTree(buffer_s=5.0, max_extrapolation_s=0.01)
        tf.set_static("base_link", "cam", Transform.from_xyz_rpy([0, 0, 1], [0, 0, 0]))
        tf.set("odom", "base_link", Transform.from_xyz_rpy([0, 0, 0], [0, 0, 0]), 0.0)
        tf.set("odom", "base_link", Transform.from_xyz_rpy([2, 0, 0], [0, 0, math.pi / 2]), 1.0)
        T = tf.lookup("odom", "cam", 0.5)
        self.assertTrue(np.allclose(T.translation_m, [1, 0, 1]))
        p = tf.transform_point("odom", "cam", [1, 0, 0], 1.0)  # 转 90° 后相机 x 轴 = odom y
        self.assertTrue(np.allclose(p, [2, 1, 1], atol=1e-9))
        self.assertTrue(
            np.allclose(
                tf.lookup("cam", "odom", 1.0).inverse().translation_m,
                tf.lookup("odom", "cam", 1.0).translation_m,
            )
        )
        with self.assertRaises(LookupError):
            tf.lookup("odom", "cam", 3.0)  # 超出数据，需要外推
        with self.assertRaises(ValueError):
            tf.set_static("cam", "odom", Transform.identity())  # 成环
        with self.assertRaises(ValueError):
            tf.set_static("map", "cam", Transform.identity())  # 换父帧
        tf.set_static("world", "other", Transform.identity())
        with self.assertRaises(LookupError):
            tf.lookup("odom", "other")  # 不同的树

    def test_load_urdf(self) -> None:
        from emb_core.tf import TfTree
        from emb_core.urdf import UrdfModel

        m = UrdfModel.from_string(URDF)
        tf = TfTree()
        tf.load_urdf(m, {"j1": math.pi / 2}, stamp=0.0)
        p = tf.lookup("base_link", "tcp", 0.0).translation_m
        self.assertTrue(
            np.allclose(p, m.chain("base_link", "tcp").tcp_position_m([math.pi / 2, 0.0]))
        )


class PeriodicLoopTest(unittest.TestCase):
    def test_absolute_schedule_and_skip(self) -> None:
        from emb_core.rt import PeriodicLoop

        t = {"now": 0.0}
        calls: list[float] = []

        def fn(now: float) -> None:
            calls.append(now)
            if len(calls) == 3:
                t["now"] += 0.035  # 第 3 个周期执行了 35 ms（周期 10 ms）

        loop = PeriodicLoop(
            0.01, fn, clock=lambda: t["now"], sleep=lambda s: t.__setitem__("now", t["now"] + s)
        )
        st = loop.run(max_cycles=6)
        self.assertEqual(st.cycles, 6)
        self.assertEqual(st.overruns, 1)
        self.assertGreaterEqual(st.skipped, 3)
        self.assertAlmostEqual(calls[1] - calls[0], 0.01)
        self.assertAlmostEqual(calls[4] - calls[3], 0.01)  # 超期后重新对齐，不追赶

    def test_configure_realtime_never_raises(self) -> None:
        from emb_core.rt import configure_realtime

        rep = configure_realtime(priority=1, cpu=0, lock_memory=False, freeze_gc=False)
        self.assertIn("sched_fifo", rep)
        self.assertIn("affinity", rep)


if __name__ == "__main__":
    unittest.main()
