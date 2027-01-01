"""能力盘点 2026-09-29：材质评估、多人跟踪、地面风险、多楼层、长期建图、视觉语言模型打标签器（合成数据）。"""

from __future__ import annotations

import json
import math
import unittest

import numpy as np

from emb_core.geometry import Transform
from emb_core.types import CameraFrame, CameraIntrinsics, Pose2D


class MaterialTest(unittest.TestCase):
    def _frame(self, valid: float, rough: float = 0.0, white: bool = False):  # type: ignore[no-untyped-def]
        rng = np.random.default_rng(0)
        color = np.full((40, 40, 3), (200, 40, 40) if not white else (250, 250, 250), np.uint8)
        depth = np.full((40, 40), 0.8, np.float32)
        mask = np.zeros((40, 40), bool)
        mask[10:30, 10:30] = True
        depth[10:30, 10:30] = 0.75 + rng.normal(0, rough, (20, 20)).astype(np.float32)
        holes = rng.random((20, 20)) > valid
        sub = depth[10:30, 10:30]
        sub[holes] = 0.0
        return color, depth, mask

    def test_opaque_is_graspable(self) -> None:
        from emb_mapping.material import assess

        a = assess(*self._frame(1.0), width_m=0.04)
        self.assertEqual(a.kind, "opaque")
        self.assertTrue(a.graspable)

    def test_transparent_refused(self) -> None:
        from emb_mapping.material import assess

        a = assess(*self._frame(0.3), width_m=0.05)
        self.assertEqual(a.kind, "transparent")
        self.assertFalse(a.graspable)
        self.assertEqual(a.reason, "material_transparent")

    def test_reflective_slow_close(self) -> None:
        from emb_mapping.material import assess

        a = assess(*self._frame(1.0, rough=0.02), width_m=0.04)
        self.assertEqual(a.kind, "reflective")
        self.assertEqual(a.strategy, "slow_close")

    def test_too_wide(self) -> None:
        from emb_mapping.material import assess

        a = assess(*self._frame(1.0), width_m=0.12)
        self.assertFalse(a.graspable)
        self.assertEqual(a.reason, "too_wide_for_gripper")

    def test_fuse_majority_and_payload(self) -> None:
        from emb_mapping.material import PayloadEstimator, assess, fuse

        ok, bad = assess(*self._frame(1.0), width_m=0.04), assess(*self._frame(0.3), width_m=0.04)
        self.assertTrue(fuse([ok, ok, bad]).graspable)  # type: ignore[union-attr]
        self.assertIsNone(fuse([]))
        p = PayloadEstimator()
        self.assertAlmostEqual(p.from_effort([0, 0.1], [0, 0.55], 1), 0.5)
        self.assertTrue(p.too_heavy(0.5))


class PeopleTest(unittest.TestCase):
    @staticmethod
    def _scan(people_xy: list[tuple[float, float]], n: int = 720):  # type: ignore[no-untyped-def]
        angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
        ranges = np.full(n, np.inf)
        for px, py in people_xy:
            r, th = math.hypot(px, py), math.atan2(py, px)
            half = math.atan2(0.2, r)
            sel = np.abs((angles - th + math.pi) % (2 * math.pi) - math.pi) < half
            ranges[sel] = np.minimum(ranges[sel], r)
        return angles, ranges

    def test_track_confirm_velocity_and_crowd(self) -> None:
        from emb_mapping.people import PeopleTracker

        tr = PeopleTracker()
        for k in range(8):
            a, r = self._scan([(2.0 + 0.1 * k, 0.0), (0.0, 1.5), (-1.2, -0.5)])
            tr.step(k * 0.1, (0.0, 0.0, 0.0), a, r)
        ppl = tr.people()
        self.assertEqual(len(ppl), 3)
        mover = min(ppl, key=lambda t: abs(t.xy[1]))
        self.assertGreater(mover.x[2], 0.5)  # 约 1 m/s 向 +x
        # crowd_radius_m = 2.0：移动的人此时在 x ≈ 2.7（圈外），圈内只有 2 人 → 等级 1（慢行）；
        # 三个人都在圈内才是等级 2（原地等待）
        self.assertEqual(tr.crowd_level((0.0, 0.0)), 1)
        crowd = PeopleTracker()  # 三人都在 2 m 内 → 等级 2
        for k in range(8):
            a, r = self._scan([(1.2, 0.0), (0.0, 1.2), (-1.0, -0.6)])
            crowd.step(k * 0.1, (0.0, 0.0, 0.0), a, r)
        self.assertEqual(len(crowd.people()), 3)
        self.assertEqual(crowd.crowd_level((0.0, 0.0)), 2)
        angles, ranges = tr.predicted_obstacles((0.0, 0.0, 0.0))
        self.assertTrue(np.isfinite(ranges).sum() >= 3)
        _ = angles

    def test_static_points_ignored_and_tracks_expire(self) -> None:
        from emb_mapping.people import PeopleTracker

        tr = PeopleTracker(static_distance=lambda xs, ys: np.zeros_like(xs))  # 全是家具
        a, r = self._scan([(1.0, 0.0)])
        for k in range(5):
            tr.step(k * 0.1, (0.0, 0.0, 0.0), a, r)
        self.assertEqual(tr.people(), [])

    def test_crowd_policy(self) -> None:
        from emb_mapping.people import CrowdPolicy

        cp = CrowdPolicy()
        self.assertEqual(cp.decide(0, 0.0), (1.0, ""))
        self.assertEqual(cp.decide(2, 1.0)[1], "不好意思，借过一下")
        self.assertEqual(cp.decide(2, 2.0), (0.0, ""))  # 冷却期内不重复说


class TerrainTest(unittest.TestCase):
    def _frame(self, bump_h: float) -> tuple[CameraFrame, Transform]:
        """相机在 (0, 0, 1) 竖直向下看地面；地面 x∈[0.3, 0.5] 有一条凸起。"""
        h = w = 80
        k = CameraIntrinsics(width=w, height=h, fx=80.0, fy=80.0, cx=40.0, cy=40.0)
        vs, us = np.mgrid[0:h, 0:w]
        xc = (us - 40.0) / 80.0  # 深度 1 m 时的相机 x（= 世界 x）
        depth = np.ones((h, w), np.float32)
        depth[(xc > 0.3) & (xc < 0.5)] = 1.0 - bump_h
        # 相机光轴朝下：相机 x → 世界 x，相机 y → 世界 −y，相机 z → 世界 −z
        R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
        T = Transform(R, np.array([0.0, 0.0, 1.0]))
        return CameraFrame(np.zeros((h, w, 3), np.uint8), 0.0, depth_m=depth, intrinsics=k), T

    def test_flat_floor_ok(self) -> None:
        from emb_mapping.terrain import analyze

        f, T = self._frame(0.0)
        self.assertEqual(analyze(f, T, (0.0, 0.0)).speed_scale, 1.0)

    def test_small_bump_slows_high_step_blocks(self) -> None:
        from emb_mapping.terrain import analyze, as_scan

        f, T = self._frame(0.012)
        rep = analyze(f, T, (0.0, 0.0))
        self.assertTrue(any(c.kind == "bump" for c in rep.cells))
        self.assertEqual(rep.blocked, [])
        self.assertLess(rep.speed_scale, 1.0)
        f, T = self._frame(0.05)
        rep = analyze(f, T, (0.0, 0.0))
        self.assertTrue(rep.blocked)
        self.assertEqual(rep.speed_scale, 0.0)
        _, ranges = as_scan(rep, (0.0, 0.0, 0.0))
        self.assertTrue(np.isfinite(ranges).any())


class FloorsTest(unittest.TestCase):
    CFG = {
        "initial": "1F",
        "floors": {
            "1F": {
                "map": "maps/1f.yaml",
                "places": {"home": {"x_m": 0, "y_m": 0}, "lift": {"x_m": 5, "y_m": 0}},
            },
            "2F": {
                "map": "maps/2f.yaml",
                "places": {"lift": {"x_m": 5, "y_m": 0}, "bedroom": {"x_m": 2, "y_m": 3}},
            },
        },
        "transitions": [{"kind": "elevator", "ports": {"1F": "lift", "2F": "lift"}}],
    }

    def test_same_floor_and_cross_floor(self) -> None:
        from emb_mapping.floors import FloorSet

        fs = FloorSet.from_config(self.CFG)
        self.assertEqual([leg.action for leg in fs.route("home")], ["navigate_to"])
        legs = fs.route("bedroom")
        self.assertEqual(
            [(leg.floor, leg.action) for leg in legs],
            [
                ("1F", "navigate_to"),
                ("1F", "transition"),
                ("2F", "relocalize"),
                ("2F", "navigate_to"),
            ],
        )
        self.assertIn("电梯", fs.transition_prompt(legs[1]))

    def test_bad_config(self) -> None:
        from emb_core.errors import ConfigError
        from emb_mapping.floors import FloorSet

        bad = json.loads(json.dumps(self.CFG))
        bad["transitions"][0]["ports"]["2F"] = "nowhere"
        with self.assertRaises(ConfigError):
            FloorSet.from_config(bad)


class MapUpdateTest(unittest.TestCase):
    def _grid(self):  # type: ignore[no-untyped-def]
        from emb_mapping.occupancy import Box2D, OccupancyGrid

        # Box2D 是（中心, 半尺寸）：x ∈ [2.0, 2.2]、y ∈ [−0.5, 0.5] 的一面"墙"
        return OccupancyGrid.from_boxes([Box2D(2.1, 0.0, 0.1, 0.5)], [-1.0, -2.0, 4.0, 2.0], 0.05)

    def test_new_obstacle_needs_persistence(self) -> None:
        from emb_mapping.map_update import MapUpdateConfig, MapUpdater

        g = self._grid()
        mu = MapUpdater(g, MapUpdateConfig(min_hits=5, min_span_s=100.0))
        angles = np.array([0.0])
        ranges = np.array([1.0])  # 1 m 处出现新箱子（地图里是空的）
        for k in range(10):
            mu.accumulate((0.0, 0.0, 0.0), angles, ranges, 0.9, now_s=float(k))
        self.assertEqual(mu.proposal(now_s=10.0), [])  # 时间跨度不够（可能是人）
        for k in range(10):
            mu.accumulate((0.0, 0.0, 0.0), angles, ranges, 0.9, now_s=200.0 + k)
        ch = mu.proposal(now_s=210.0)
        self.assertTrue(any(c.kind == "add" for c in ch))
        new = mu.apply(ch)
        ix, iy = new.world_to_cell(1.0, 0.0)
        self.assertEqual(int(new.grid[iy, ix]), 1)
        self.assertEqual(int(g.grid[iy, ix]), 0)  # 原地图不变

    def test_low_localization_ignored_and_removed_wall(self) -> None:
        from emb_mapping.map_update import MapUpdateConfig, MapUpdater

        mu = MapUpdater(self._grid(), MapUpdateConfig(min_hits=5, min_span_s=0.0))
        self.assertFalse(mu.accumulate((0.0, 0.0, 0.0), np.array([0.0]), np.array([3.5]), 0.2, 0.0))
        for k in range(8):  # 光束穿过 x = 2.0 ~ 2.2 的"墙"打到 3.5 m：墙被搬走了
            mu.accumulate((0.0, 0.0, 0.0), np.array([0.0]), np.array([3.5]), 0.9, now_s=float(k))
        self.assertTrue(any(c.kind == "remove" for c in mu.proposal(now_s=8.0)))
        self.assertTrue(any("-" in row for row in mu.preview(mu.proposal(now_s=8.0))))


class VlmLabelerTest(unittest.TestCase):
    def test_png_and_parse(self) -> None:
        from emb_mapping.vlm_labeler import encode_png, parse_labels

        png = encode_png(np.zeros((4, 5, 3), np.uint8))
        self.assertTrue(png.startswith(b"\x89PNG"))
        vocab = ["cup", "remote", "book"]
        self.assertEqual(
            parse_labels('好的 {"labels": [["remote", 0.9], ["cat", 0.8], ["cup", 1.7]]}', vocab),
            [("cup", 1.0), ("remote", 0.9)],
        )
        self.assertEqual(parse_labels("不知道", vocab), [])

    def test_chat_labeler_with_fake_server_and_cache(self) -> None:
        from emb_mapping.vlm_labeler import CachingLabeler, VlmChatLabeler

        calls: list[dict] = []

        def post(url: str, body: bytes, headers: dict[str, str]) -> bytes:
            calls.append(json.loads(body))
            return json.dumps(
                {"choices": [{"message": {"content": '{"labels": [["remote", 0.8]]}'}}]}
            ).encode()

        lab = CachingLabeler(VlmChatLabeler("http://127.0.0.1:8000/v1", "qwen-vl", post=post))
        crop = np.full((20, 20, 3), 90, np.uint8)
        self.assertEqual(lab.label(crop, ["remote", "cup"]), [("remote", 0.8)])
        self.assertEqual(lab.label(crop, ["remote", "cup"]), [("remote", 0.8)])
        self.assertEqual(len(calls), 1)  # 第二次命中缓存
        self.assertIn("image_url", json.dumps(calls[0]))

    def test_failures_are_quiet_and_urls_restricted(self) -> None:
        from emb_core.errors import ConfigError
        from emb_mapping.vlm_labeler import VlmChatLabeler

        def post(url: str, body: bytes, headers: dict[str, str]) -> bytes:
            raise TimeoutError("slow")

        lab = VlmChatLabeler("https://vlm.example.com/v1", "m", post=post)
        self.assertEqual(lab.label(np.zeros((8, 8, 3), np.uint8), ["cup"]), [])
        self.assertIn("TimeoutError", lab.last_error)
        with self.assertRaises(ConfigError):
            VlmChatLabeler("http://10.0.0.5/v1", "m")

    def test_make_labeler(self) -> None:
        from emb_mapping.open_vocab import make_labeler
        from emb_mapping.vlm_labeler import CachingLabeler

        self.assertIsInstance(
            make_labeler({"type": "vlm_chat", "url": "http://127.0.0.1:1/v1"}), CachingLabeler
        )
        self.assertIsInstance(
            make_labeler({"type": "http_detector", "url": "http://127.0.0.1:2/label"}),
            CachingLabeler,
        )


_ = Pose2D

if __name__ == "__main__":
    unittest.main()
