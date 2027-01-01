"""执行监控（差距 §2 任务执行）。"""

from __future__ import annotations

import unittest

from emb_core.interfaces import PlanStep
from emb_task.monitor import ExecutionMonitor, MonitorConfig

OBJS = [
    {"id": "obj_1", "held_by": None},
    {"id": "obj_2", "held_by": "left"},
    {"id": "bowl", "held_by": None},
]
SURF = ["table", "counter"]


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class MonitorTest(unittest.TestCase):
    def test_preconditions(self) -> None:
        m = ExecutionMonitor()
        ok = m.check_step(0, PlanStep("pick_object", {"object_id": "obj_1"}), OBJS, None, SURF)
        self.assertIsNone(ok)
        gone = m.check_step(1, PlanStep("pick_object", {"object_id": "obj_9"}), OBJS, None, SURF)
        self.assertEqual((gone.kind, gone.action), ("precondition", "replan"))
        full = m.check_step(1, PlanStep("pick_object", {"object_id": "obj_1"}), OBJS, "obj_2", SURF)
        self.assertIn("手里已经", full.detail)
        held = m.check_step(1, PlanStep("pick_object", {"object_id": "obj_2"}), OBJS, None, SURF)
        self.assertIn("正在被拿着", held.detail)
        no_bowl = m.check_step(
            2, PlanStep("place_on", {"surface": "counter", "near": "bowl9"}), OBJS, "obj_1", SURF
        )
        self.assertIn("容器", no_bowl.detail)
        empty = m.check_step(2, PlanStep("place_on", {"surface": "counter"}), OBJS, None, SURF)
        self.assertIn("手里没有", empty.detail)
        bad = m.check_step(3, PlanStep("look_at", {"surface": "attic"}), OBJS, None, SURF)
        self.assertEqual(bad.action, "abort")
        self.assertEqual(len(m.violations), 6)

    def test_timeout_and_stall(self) -> None:
        clk = Clock()
        m = ExecutionMonitor(MonitorConfig(stall_s=10.0), clock=clk)
        m.start(
            0, PlanStep("navigate_to", {"target": "table"}), path_length_m=3.0
        )  # 预算 2·3/0.15 + 20 = 60 s
        clk.t = 9.0
        self.assertIsNone(m.poll())
        m.progress()
        clk.t = 18.0
        self.assertIsNone(m.poll())
        clk.t = 29.5
        v = m.poll()
        self.assertEqual(v.kind, "stalled")
        m.start(1, PlanStep("navigate_to", {"target": "table"}), path_length_m=3.0)
        for t in range(30, 95, 5):
            clk.t = float(t)
            m.progress()
            v = m.poll()
            if v is not None:
                break
        self.assertEqual(v.kind, "timeout")
        self.assertIsNone(m.poll())  # 报告一次后不重复报


if __name__ == "__main__":
    unittest.main()
