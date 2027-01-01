"""指标、追踪、配置 schema、取消令牌（差距 v7 G7 / G9 / G11）。"""

from __future__ import annotations

import threading
import unittest

from emb_core.cancel import Cancelled, CancelToken
from emb_core.errors import ConfigError
from emb_core.metrics import Registry
from emb_core.schema import NAV, nav_cross_checks, require, validate
from emb_core.tracing import Tracer


class MetricsTest(unittest.TestCase):
    def test_counter_gauge_histogram_render(self) -> None:
        r = Registry(prefix="t_")
        c = r.counter("tasks_total", "任务数", ["status"])
        c.inc(status="succeeded")
        c.inc(2, status="failed")
        self.assertEqual(c.value(status="failed"), 2)
        g = r.gauge("conf", "置信度")
        g.set(0.8)
        h = r.histogram("dur", "耗时", ["skill"], buckets=(1, 5))
        h.observe(0.5, skill="pick")
        h.observe(3.0, skill="pick")
        h.observe(9.0, skill="pick")
        self.assertEqual(h.count(skill="pick"), 3)
        text = r.render()
        for line in (
            't_tasks_total{status="failed"} 2',
            "# TYPE t_dur histogram",
            't_dur_bucket{skill="pick",le="1"} 1',
            't_dur_bucket{skill="pick",le="5"} 2',
            't_dur_bucket{skill="pick",le="+Inf"} 3',
            't_dur_count{skill="pick"} 3',
            "t_conf 0.8",
        ):
            self.assertIn(line, text)
        with self.assertRaises(ValueError):
            c.inc(status="x", extra="y")
        with self.assertRaises(ValueError):
            c.inc(-1, status="x")
        with self.assertRaises(ValueError):
            r.gauge("tasks_total")  # 同名不同类型
        self.assertIs(r.counter("tasks_total", "", ["status"]), c)

    def test_thread_safe(self) -> None:
        r = Registry()
        c = r.counter("n")

        def work() -> None:
            for _ in range(1000):
                c.inc()

        ts = [threading.Thread(target=work) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(c.value(), 4000)


class TracingTest(unittest.TestCase):
    def test_span_tree_and_first_error(self) -> None:
        tr = Tracer(keep=5)
        with tr.span("task", instruction="x") as root:
            with tr.span("navigate_to", target="table"):
                pass
            with tr.span("pick_object") as s:
                with tr.span("ik"):
                    pass
                s.fail("grasp_missed")
        self.assertEqual([c.name for c in root.children], ["navigate_to", "pick_object"])
        self.assertEqual(root.first_error().name, "pick_object")
        self.assertEqual(root.children[0].trace_id, root.trace_id)
        d = tr.recent()[-1].to_dict()
        self.assertEqual(d["children"][1]["error"], "grasp_missed")
        self.assertEqual(len(list(root.walk())), 4)

    def test_exception_marks_error_and_threads_isolated(self) -> None:
        tr = Tracer()
        with self.assertRaises(RuntimeError), tr.span("task"):
            raise RuntimeError("boom")
        self.assertEqual(tr.recent()[-1].status, "error")
        seen: list[str | None] = []

        def other() -> None:
            seen.append(tr.current.name if tr.current else None)

        with tr.span("main"):
            t = threading.Thread(target=other)
            t.start()
            t.join()
        self.assertEqual(seen, [None])  # 线程本地：别的线程看不到这个 span


class SchemaTest(unittest.TestCase):
    def test_nav_schema(self) -> None:
        good = {
            "map": {},
            "places": {"home": {"x_m": 0, "y_m": 0}, "table": {"x_m": 1, "y_m": 2}},
            "world": {
                "surfaces": {
                    "t": {
                        "bounds_xy_m": [0, 0, 1, 1],
                        "z_m": 0.75,
                        "place": "table",
                        "names": ["餐桌"],
                    }
                }
            },
        }
        self.assertEqual(validate(good, NAV), [])
        self.assertEqual(nav_cross_checks(good), [])
        bad = {
            "map": {},
            "places": {"table": {"x_m": "1"}},
            "world": {"surfaces": {"t": {"bounds_xy_m": [1, 1, 0], "z_m": 2.0, "place": "attic"}}},
        }
        errs = validate(bad, NAV)
        joined = "\n".join(errs)
        for part in (
            "places.home: 缺少必填项",
            "places.table.x_m: 应为 number",
            "places.table.y_m: 缺少必填项",
            "bounds_xy_m: 至少 4 项",
            "z_m: 应 ≤ 1.6",
        ):
            self.assertIn(part, joined)
        self.assertIn("attic", nav_cross_checks(bad)[0])
        with self.assertRaises(ConfigError):
            require(bad, NAV, "导航配置")

    def test_bounds_check_and_additional(self) -> None:
        errs = validate(
            {"bounds_xy_m": [1, 1, 0, 0], "z_m": 0.7, "place": "p"},
            NAV["properties"]["world"]["properties"]["surfaces"]["values"],
        )  # type: ignore[index]
        self.assertTrue(any("min < max" in e for e in errs))
        self.assertEqual(
            validate(
                {"a": 1, "b": 2}, {"type": "object", "properties": {"a": {}}, "additional": False}
            ),
            ["b: 未知字段"],
        )


class CancelTest(unittest.TestCase):
    def test_cancel(self) -> None:
        t = CancelToken()
        t.check()
        self.assertFalse(t.wait(0.0))
        t.cancel("operator_cancel")
        self.assertTrue(t.cancelled)
        with self.assertRaises(Cancelled) as cm:
            t.check()
        self.assertIn("operator_cancel", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
