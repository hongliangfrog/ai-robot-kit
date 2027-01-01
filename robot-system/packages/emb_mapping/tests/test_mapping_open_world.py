"""开放词汇感知 + 场景图（ADR-0023）：属性、打标签器替身、实例融合、支撑面关系、空位。合成数据，无仿真。"""

from __future__ import annotations

import unittest

import numpy as np

from emb_mapping.attributes import describe, dominant_color, shape_class, size_class
from emb_mapping.open_vocab import KeywordLabeler, OpenVocabDetector
from emb_mapping.scene_graph import SceneGraph, Surface


def px(rgb: tuple[int, int, int], n: int = 50) -> np.ndarray:
    return np.tile(np.array(rgb, dtype=np.uint8), (n, 1))


class AttributesTest(unittest.TestCase):
    def test_colors(self) -> None:
        cases = {
            (217, 51, 51): "red",
            (235, 204, 38): "yellow",
            (51, 178, 76): "green",
            (51, 102, 217): "blue",
            (140, 64, 191): "purple",
            (242, 128, 25): "orange",
            (240, 240, 240): "white",
            (20, 20, 20): "black",
            (128, 128, 128): "gray",
            (110, 60, 20): "brown",
        }
        for rgb, name in cases.items():
            with self.subTest(rgb=rgb):
                self.assertEqual(dominant_color(px(rgb)), name)

    def test_size_and_shape(self) -> None:
        self.assertEqual(size_class((0.03, 0.03, 0.03)), "small")
        self.assertEqual(size_class((0.10, 0.10, 0.04)), "medium")
        self.assertEqual(shape_class((0.03, 0.03, 0.03), 0.95), "box")
        self.assertEqual(shape_class((0.03, 0.03, 0.07), 0.8), "tall")
        self.assertEqual(shape_class((0.10, 0.10, 0.03), 0.5), "open")
        a = describe(px((217, 51, 51)), (0.03, 0.03, 0.03), 0.95)
        self.assertEqual(a.describe_zh("方块"), "小的红色方块")


class _Seg:
    """分割器替身：返回固定候选（特征、掩码、框）。"""

    def __init__(self, cands) -> None:  # type: ignore[no-untyped-def]
        self._c = cands
        self.catalog = None
        self.camera_pose = lambda: None

    def candidates(self, frame):  # type: ignore[no-untyped-def]
        return self._c


class _Frame:
    def __init__(self, img: np.ndarray) -> None:
        self.color = img


class OpenVocabTest(unittest.TestCase):
    def test_unknown_objects_still_detected_with_attributes(self) -> None:
        from emb_mapping.rgbd_detector import Features, ObjectCatalog, Prototype

        img = np.zeros((20, 40, 3), dtype=np.uint8)
        img[:, :20] = (217, 51, 51)
        img[:, 20:] = (140, 64, 191)
        m1 = np.zeros((20, 40), bool)
        m1[:, :20] = True
        m2 = ~m1
        hist = np.zeros(49)
        f1 = Features(hist, np.array([0.03, 0.03, 0.03]), 0.03, 0.95)
        f2 = Features(hist, np.array([0.044, 0.036, 0.024]), 0.024, 0.9)
        hist = np.zeros(49)
        hist[2] = 1.0  # 红色
        f1 = Features(hist, np.array([0.03, 0.03, 0.03]), 0.03, 0.95)
        purple = np.zeros(49)
        purple[40] = 1.0
        f2 = Features(purple, np.array([0.044, 0.036, 0.024]), 0.024, 0.9)
        cat = ObjectCatalog(
            [Prototype("cube", hist, np.array([0.03, 0.03, 0.03]), 0.03, 0.95)], max_distance=0.3
        )
        seg = _Seg([(f1, m1, (0, 0, 20, 20)), (f2, m2, (20, 0, 40, 20))])
        det = OpenVocabDetector(seg, cat, KeywordLabeler([("purple", "*", "box")]), ["box", "cup"])  # type: ignore[arg-type]
        out = det.detect(_Frame(img))  # type: ignore[arg-type]
        self.assertEqual(
            [(d.label, d.source) for d in out], [("cube", "catalog"), ("box", "labeler")]
        )
        self.assertEqual(out[1].attributes.color, "purple")
        # 没有打标签器：未知物体为 generic "object"，但仍带属性
        det2 = OpenVocabDetector(seg, cat)  # type: ignore[arg-type]
        self.assertEqual(det2.detect(_Frame(img))[1].label, "object")  # type: ignore[arg-type]


class SceneGraphTest(unittest.TestCase):
    def make(self) -> SceneGraph:
        return SceneGraph(
            [
                Surface("table", (1.45, 8.33, 2.55, 9.0), 0.751, names=("餐桌",), place="table"),
                Surface("counter", (0.05, 6.5, 0.6, 8.85), 0.92, names=("柜台",), place="counter"),
            ]
        )

    def test_instances_fuse_and_relate(self) -> None:
        g = self.make()
        a = describe(px((217, 51, 51)), (0.03, 0.03, 0.03), 0.95)
        o1 = g.observe("cube", np.array([2.46, 8.42, 0.766]), 0.0, 0.8, a)
        o2 = g.observe("cube", np.array([2.47, 8.42, 0.766]), 1.0, 0.8, a)
        self.assertIs(o1, o2)
        self.assertEqual(o1.surface, "table")
        other = g.observe("cube", np.array([2.30, 8.42, 0.766]), 1.0, 0.8, a)
        self.assertIsNot(other, o1)  # 同类不同实例
        self.assertEqual(len(g.on_surface("table")), 2)
        # 原型库说 object、打标签器说 cube：同位置同颜色合并为 cube
        g.observe("object", np.array([2.46, 8.42, 0.766]), 2.0, 0.5, a)
        self.assertEqual(len(g.objects), 2)
        self.assertEqual(g.objects[o1.id].category, "cube")

    def test_hold_place_and_free_spot(self) -> None:
        g = self.make()
        a = describe(px((51, 178, 76)), (0.03, 0.03, 0.06), 0.8)
        o = g.observe("cup", np.array([0.3, 7.5, 0.95]), 0.0, 0.9, a)
        spot = g.free_spot("counter", prefer_xy=(0.9, 7.5))
        self.assertIsNotNone(spot)
        self.assertGreater(float(np.hypot(spot[0] - 0.3, spot[1] - 7.5)), 0.05)  # 避开杯子
        self.assertLessEqual(spot[0], 0.6 - 0.04)  # 离台面边缘留余量
        g.mark_held(o.id, "right")
        self.assertEqual(g.on_surface("counter"), [])
        g.mark_placed(o.id, np.array([2.0, 8.6, 0.78]), 5.0)
        self.assertEqual(g.objects[o.id].surface, "table")
        d = g.to_prompt_dict(5.0, {"cup": "杯子"})
        self.assertEqual(d["物体"][0]["描述"], "中等的绿色杯子")

    def test_adjacent_objects_do_not_merge(self) -> None:
        # 回归：红方块（小）与 5 cm 外的红杯子（中）不能被关联成同一个实例
        g = self.make()
        cube = describe(px((217, 51, 51)), (0.03, 0.03, 0.03), 0.95)
        cup = describe(px((217, 38, 51)), (0.032, 0.032, 0.06), 0.8)
        o1 = g.observe("cube", np.array([2.46, 8.42, 0.766]), 0.0, 0.9, cube)
        o2 = g.observe("object", np.array([2.51, 8.42, 0.78]), 0.0, 0.5, cup)
        self.assertIsNot(o1, o2)
        # 同一个方块的新观测（1.5 cm 抖动）仍能关联
        self.assertIs(g.observe("object", np.array([2.472, 8.43, 0.766]), 1.0, 0.5, cube), o1)
        # 颜色不同不合并
        yellow = describe(px((235, 204, 38)), (0.03, 0.03, 0.03), 0.95)
        self.assertIsNot(g.observe("cube", np.array([2.465, 8.42, 0.766]), 1.0, 0.9, yellow), o1)

    def test_forget_near_keeps_held(self) -> None:
        g = self.make()
        o = g.observe("cup", np.array([2.0, 8.6, 0.78]), 0.0, 0.9)
        g.observe("cube", np.array([2.2, 8.6, 0.77]), 0.0, 0.9)
        self.assertEqual(g.forget_near("table", keep=[o.id]), 1)
        self.assertEqual(list(g.objects), [o.id])


if __name__ == "__main__":
    unittest.main()
