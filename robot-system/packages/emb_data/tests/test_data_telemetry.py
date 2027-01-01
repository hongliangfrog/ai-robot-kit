"""任务遥测：事件写入、降采样、统计（纯标准库 + numpy）。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_data.telemetry import TelemetryWriter, read_events, summarize_events


class TelemetryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.jsonl"
        self.t = [0.0]
        self.w = TelemetryWriter(self.path, lambda: self.t[0], pose_period_s=0.5)

    def tearDown(self) -> None:
        self.w.close()
        self.tmp.cleanup()

    def test_events_and_cleaning(self) -> None:
        self.w.emit(
            "mission", phase="start", instruction="把方块放到碗里", plan=[{"skill": "pick"}]
        )
        self.w.emit(
            "skill",
            phase="end",
            name="pick",
            status="failed",
            reason="grasp_missed",
            value=np.float32(1.5),
            bad=math.nan,
            arr=np.arange(3),
        )
        self.w.flush()
        ev = read_events(self.path)
        self.assertEqual([e["kind"] for e in ev], ["mission", "skill"])
        self.assertEqual(ev[0]["instruction"], "把方块放到碗里")
        self.assertIsNone(ev[1]["bad"])  # NaN → null（JSON 合法）
        self.assertEqual(ev[1]["arr"], [0, 1, 2])
        self.assertAlmostEqual(ev[1]["value"], 1.5)

    def test_pose_downsampling(self) -> None:
        for k in range(10):
            self.t[0] = k * 0.2
            self.w.pose(1.0, 2.0, 0.1, true_x=1.01, true_y=2.0)
        self.w.flush()
        poses = [e for e in read_events(self.path) if e["kind"] == "pose"]
        self.assertEqual(len(poses), 4)  # t = 0, 0.6, 1.2, 1.8

    def test_summary(self) -> None:
        self.w.emit("skill", phase="end", name="pick", status="failed", reason="grasp_missed")
        self.w.emit("recovery", name="reperceive")
        self.w.emit("skill", phase="end", name="pick", status="succeeded", reason="done")
        self.w.emit("mission", phase="end", success=True)
        self.w.pose(1.0, 2.0, 0.0, true_x=1.03, true_y=2.04)
        self.w.flush()
        s = summarize_events(read_events(self.path))
        self.assertEqual(s["skills"]["pick"], {"failed": 1, "succeeded": 1})
        self.assertEqual(s["recoveries"], {"reperceive": 1})
        self.assertEqual(s["missions"], {"total": 1, "succeeded": 1})
        self.assertAlmostEqual(s["localization_error_m"]["median"], 0.05, places=6)
        self.assertIn("pick: grasp_missed", s["failure_reasons"])


if __name__ == "__main__":
    unittest.main()
