"""飞行记录器 + 上机就绪检查（路线图 A1 / A4）。不依赖仿真与硬件。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_apps.flight_recorder import FlightRecorder, list_records, load, summarize, to_camera_frame
from emb_core.geometry import Transform
from emb_core.types import CameraFrame, CameraIntrinsics

ROOT = Path(__file__).resolve().parents[3]


def frame(v: int) -> CameraFrame:
    K = CameraIntrinsics(8, 6, 5.0, 5.0, 4.0, 3.0)
    return CameraFrame(
        color=np.full((6, 8, 3), v, np.uint8),
        stamp_s=float(v),
        depth_m=np.full((6, 8), 0.5 + v / 100, np.float32),
        intrinsics=K,
    )


class FlightRecorderTest(unittest.TestCase):
    def test_ring_buffer_record_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rec = FlightRecorder(d, max_frames=3)
            T = Transform(np.eye(3), np.array([1.0, 2.0, 1.2]))
            for i in range(5):
                rec.push(frame(i), T, float(i))
            p = rec.record(
                "pick_object: grasp_missed",
                {
                    "task_id": "ab12",
                    "instruction": "把黄色的方块放到柜台上",
                    "explanation": {"code": "E-MAN-002"},
                    "world": [{"id": "obj_2", "position": np.array([1.0, 2.0])}],
                },
            )
            self.assertIsNotNone(p)
            self.assertIn("grasp_missed", p.name)
            r = load(p)
            self.assertEqual(r.reason, "pick_object: grasp_missed")
            self.assertEqual(r.meta["world"][0]["position"], [1.0, 2.0])  # numpy 可序列化
            self.assertEqual([f.stamp_s for f in r.frames], [2.0, 3.0, 4.0])  # 只留最近 3 帧
            np.testing.assert_allclose(r.frames[0].T_world_cam[:3, 3], [1.0, 2.0, 1.2])
            cf = to_camera_frame(r.frames[-1])
            self.assertEqual((cf.intrinsics.fx, cf.color[0, 0, 0]), (5.0, 4))
            self.assertAlmostEqual(float(cf.depth_m[0, 0]), 0.54, places=5)

    def test_prune_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rec = FlightRecorder(d, max_records=3)
            for i in range(5):
                rec.record(
                    f"navigate_to: blocked {i}",
                    {"task_id": str(i), "explanation": {"code": "E-NAV-001"}},
                )
            rec.record("pick: grasp_missed", {"explanation": {"code": "E-MAN-002"}})
            paths = list_records(d)
            self.assertEqual(len(paths), 3)
            counts = dict(summarize([load(p) for p in paths]))
            self.assertEqual(counts, {"E-NAV-001": 2, "E-MAN-002": 1})

    def test_disabled_and_never_raises(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            off = FlightRecorder(d, enabled=False)
            off.push(frame(1), Transform(np.eye(3), np.zeros(3)), 0.0)
            self.assertIsNone(off.record("x", {}))
            self.assertEqual(list_records(d), [])
            bad = FlightRecorder(Path(d) / "file")
            (Path(d) / "file").write_text("not a dir")
            self.assertIsNone(bad.record("x", {}))  # 写盘失败只记日志，不抛异常


class PreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        import preflight

        cls.pf = preflight

    def test_sim_generalist_is_ready(self) -> None:
        r = self.pf.run("humanoid_general", generalist=True)
        self.assertEqual([c.name for c in r.blocking], [], r.render())
        names = {c.name for c in r.items if c.level == "ok"}
        self.assertIn("台面登记（通用模式）", names)

    def test_real_template_lists_blockers_with_fixes(self) -> None:
        r = self.pf.run("humanoid_real", generalist=True)
        blocking = {c.name for c in r.blocking}
        for must in ("地图", "命名地点", "台面登记（通用模式）", "外参标定"):
            self.assertIn(must, blocking, r.render())
        self.assertTrue(all(c.fix for c in r.blocking), r.render())

    def test_world_checks(self) -> None:
        rep = self.pf.Report()
        nav = {
            "places": {"home": {}, "table": {}},
            "world": {
                "surfaces": {
                    "table": {
                        "bounds_xy_m": [0, 0, 1, 1],
                        "z_m": 0.75,
                        "place": "table",
                        "names": ["餐桌"],
                    },
                    "bad": {"bounds_xy_m": [1, 1, 0, 0], "z_m": 0.75, "place": "attic"},
                }
            },
        }
        self.pf.check_world(rep, nav, ROOT / "configs")
        fail = next(c for c in rep.items if c.name.startswith("台面登记"))
        self.assertEqual(fail.level, "fail")
        for part in ("bounds_xy_m 非法", "'attic'", "names"):
            self.assertIn(part, fail.detail)

    def test_json_output(self) -> None:
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = self.pf.main(["--experiment", "humanoid_general", "--generalist", "--json"])
        d = json.loads(buf.getvalue())
        self.assertEqual((code, d["ok"]), (0, True))


if __name__ == "__main__":
    unittest.main()
