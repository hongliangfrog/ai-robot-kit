from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_core.clock import SimClock
from emb_core.errors import ConfigError
from emb_eval import (
    EvalProtocol,
    EvalReport,
    EvalRunner,
    SimReachTask,
    compare,
    fisher_exact_two_sided,
    latency_stats,
    summarize,
    wilson_interval,
    write_report,
)
from emb_eval.report import load_results
from emb_eval.runner import TrialResult
from emb_hal import RobotAssembly, SimArm
from emb_policies import GoalReachPolicy
from emb_safety import EffortGuard, JointLimitFilter, SafetyChain
from emb_skills import LoopConfig

NAMES = ("main/j1", "main/j2")


class TestStats(unittest.TestCase):
    def test_wilson_known_values(self) -> None:
        # 参考值：statsmodels proportion_confint(8, 10, method="wilson")
        p = wilson_interval(8, 10)
        self.assertAlmostEqual(p.low, 0.4901624, places=6)
        self.assertAlmostEqual(p.high, 0.9433178, places=6)
        self.assertEqual(wilson_interval(0, 20).low, 0.0)
        self.assertEqual(wilson_interval(20, 20).high, 1.0)
        self.assertEqual(wilson_interval(0, 0).trials, 0)

    def test_fisher_known_values(self) -> None:
        # 参考值：scipy.stats.fisher_exact([[8, 2], [1, 5]]) → p = 0.0349650
        self.assertAlmostEqual(fisher_exact_two_sided(8, 10, 1, 6), 0.0349650, places=6)
        self.assertAlmostEqual(fisher_exact_two_sided(5, 10, 5, 10), 1.0, places=9)

    def test_latency(self) -> None:
        s = latency_stats([0.001, 0.002, 0.003, 0.004])
        self.assertAlmostEqual(s.p50_s, 0.0025)
        self.assertTrue(np.isnan(latency_stats([]).mean_s))


class TestProtocol(unittest.TestCase):
    def cfg(self) -> dict:
        return {
            "trials_per_condition": 3,
            "seed": 7,
            "shuffle": True,
            "conditions": [{"name": "a", "params": {"x": 1}}, {"name": "b"}],
        }

    def test_deterministic_and_complete(self) -> None:
        p = EvalProtocol.from_dict(self.cfg())
        t1, t2 = p.trials(), p.trials()
        self.assertEqual(
            [(t.condition.name, t.repeat, t.seed) for t in t1],
            [(t.condition.name, t.repeat, t.seed) for t in t2],
        )
        self.assertEqual(len(t1), 6)
        self.assertEqual(
            sorted((t.condition.name, t.repeat) for t in t1),
            [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2)],
        )
        self.assertEqual(len({t.seed for t in t1}), 6)

    def test_fingerprint_changes_with_content(self) -> None:
        a = EvalProtocol.from_dict(self.cfg()).fingerprint()
        cfg = self.cfg()
        cfg["trials_per_condition"] = 4
        self.assertNotEqual(a, EvalProtocol.from_dict(cfg).fingerprint())

    def test_invalid(self) -> None:
        with self.assertRaises(ConfigError):
            EvalProtocol.from_dict({"conditions": []})
        with self.assertRaises(ConfigError):
            EvalProtocol.from_dict({"conditions": [{"name": "a"}, {"name": "a"}]})
        with self.assertRaises(ConfigError):
            EvalProtocol.from_dict({"conditions": [{"name": "a"}], "typo": 1})


def make_runner(
    clock: SimClock, protocol: EvalProtocol, chains: dict | None = None, effort: float = 0.0
) -> EvalRunner:
    arm = SimArm(
        name="main", num_joints=2, clock=clock, max_velocity_rad_s=3.0, effort_per_rad_nm=effort
    )
    robot = RobotAssembly(arms={"main": arm})
    robot.connect()
    safety = chains or {"main": SafetyChain([JointLimitFilter([-2.0, -2.0], [2.0, 2.0])])}
    return EvalRunner(
        robot,
        GoalReachPolicy(NAMES, gain=0.5, horizon=5),
        safety,
        SimReachTask(tolerance_rad=0.02),
        clock,
        LoopConfig(timeout_s=4.0),
        protocol,
        auto_reset_safety=True,
    )


class TestRunnerAndReport(unittest.TestCase):
    def protocol(self) -> EvalProtocol:
        return EvalProtocol.from_dict(
            {
                "trials_per_condition": 4,
                "seed": 1,
                "conditions": [
                    {"name": "reachable", "params": {"goal_q_rad": [0.5, -0.3], "noise_rad": 0.05}},
                    {"name": "unreachable", "params": {"goal_q_rad": [3.0, 0.0]}},
                ],
            }
        )

    def test_end_to_end_and_report_roundtrip(self) -> None:
        clock = SimClock()
        protocol = self.protocol()
        run = make_runner(clock, protocol).run()
        self.assertEqual(len(run.results), 8)
        report = summarize(
            run.results,
            "unit",
            protocol.fingerprint(),
            run.planned_trials,
            ["reachable", "unreachable"],
        )
        reach = report.condition("reachable")
        unreach = report.condition("unreachable")
        self.assertIsNotNone(reach)
        self.assertIsNotNone(unreach)
        assert reach is not None and unreach is not None
        self.assertEqual(reach.success.successes, 4)
        self.assertEqual(unreach.success.successes, 0)
        self.assertEqual(dict(unreach.failure_reasons), {"timeout": 4})
        self.assertGreater(report.safety["clamped_steps"], 0)
        self.assertGreater(report.latency_ms["count"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            out = write_report(report, run.results, tmp)
            loaded = EvalReport.load(Path(out) / "report.json")
            self.assertEqual(loaded.overall.successes, 4)
            self.assertIn("reachable", (Path(out) / "report.md").read_text(encoding="utf-8"))
            self.assertEqual(len(load_results(Path(out) / "episodes.jsonl")), 8)

    def test_results_reproducible(self) -> None:
        a = make_runner(SimClock(), self.protocol()).run().results
        b = make_runner(SimClock(), self.protocol()).run().results
        self.assertEqual(
            [r.info["final_error_rad"] for r in a], [r.info["final_error_rad"] for r in b]
        )

    def test_latched_safety_stops_real_robot_eval(self) -> None:
        clock = SimClock()
        chains = {"main": SafetyChain([EffortGuard([0.5, 0.5])])}
        runner = make_runner(clock, self.protocol(), chains, effort=100.0)
        runner.auto_reset_safety = False
        run = runner.run()
        self.assertEqual(len(run.results), 1)
        self.assertTrue(run.stopped_reason.startswith("safety_latched"))
        self.assertTrue(run.results[0].reason.startswith("safety_estop"))


def _report(successes: dict[str, tuple[int, int]], p95_ms: float, fp: str = "x") -> EvalReport:
    results = []
    i = 0
    for cond, (s, n) in successes.items():
        for k in range(n):
            results.append(
                TrialResult(
                    i,
                    cond,
                    k,
                    0,
                    "succeeded" if k < s else "failed",
                    "" if k < s else "timeout",
                    1.0,
                    10,
                    inference_latencies_s=[p95_ms / 1000.0],
                )
            )
            i += 1
    return summarize(results, "e", fp)


class TestRegression(unittest.TestCase):
    def test_significant_drop_detected(self) -> None:
        base = _report({"a": (45, 50)}, 10.0)
        cur = _report({"a": (30, 50)}, 10.0)
        r = compare(cur, base)
        self.assertTrue(r.regressed)
        self.assertTrue(r.conditions[0].regressed)

    def test_small_sample_noise_not_flagged(self) -> None:
        base = _report({"a": (8, 10)}, 10.0)
        cur = _report({"a": (6, 10)}, 10.0)
        self.assertFalse(compare(cur, base).regressed)

    def test_latency_and_incomparable(self) -> None:
        self.assertTrue(
            compare(_report({"a": (5, 5)}, 20.0), _report({"a": (5, 5)}, 10.0)).latency_regressed
        )
        r = compare(_report({"a": (5, 5)}, 10.0, fp="x"), _report({"a": (5, 5)}, 10.0, fp="y"))
        self.assertFalse(r.comparable)
        self.assertTrue(r.regressed)
        self.assertIn("不可比", r.render_markdown())

    def test_report_version_checked(self) -> None:
        d = _report({"a": (1, 1)}, 1.0).to_dict()
        d["report_version"] = 99
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.json"
            p.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(ConfigError):
                EvalReport.load(p)


if __name__ == "__main__":
    unittest.main()
