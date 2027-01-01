"""控制导航待办 E1：导航质量指标。"""

from __future__ import annotations

import unittest

import numpy as np


class NavMetricsTest(unittest.TestCase):
    def test_straight_line(self) -> None:
        from emb_eval.nav_metrics import compare, nav_metrics

        xs = np.linspace(0, 2, 41)
        trace = [(x, 0.05, 0.0) for x in xs]
        m = nav_metrics(
            trace,
            [(0, 0), (2, 0)],
            dt=0.1,
            clearance=lambda x, y: 1.0 - abs(y),
            goal=(2.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(m["lateral_rms_m"], 0.05, places=6)
        self.assertAlmostEqual(m["traveled_m"], 2.0, places=6)
        self.assertAlmostEqual(m["spl"], 1.0, places=6)
        self.assertAlmostEqual(m["accel_rms_m_s2"], 0.0, places=6)
        self.assertAlmostEqual(m["min_clearance_m"], 0.95, places=6)
        self.assertAlmostEqual(m["goal_error_m"], 0.05, places=6)
        self.assertIn("| a |", compare({"a": m}))

    def test_detour_lowers_spl(self) -> None:
        from emb_eval.nav_metrics import nav_metrics

        trace = [(0, 0), (1, 1), (2, 0)]
        m = nav_metrics(trace, [(0, 0), (2, 0)], dt=0.1, success=True)
        self.assertLess(m["spl"], 1.0)
        self.assertEqual(nav_metrics(trace, [(0, 0), (2, 0)], dt=0.1, success=False)["spl"], 0.0)


if __name__ == "__main__":
    unittest.main()
