"""数据引擎（差距 §2 学习与数据）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from emb_data.data_engine import DataEngine, Sample


class DataEngineTest(unittest.TestCase):
    def test_ingest_dedup_persist(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            idx = Path(d) / "index.jsonl"
            e = DataEngine(idx)
            self.assertTrue(
                e.ingest(Sample("failure", "pick_object", "/rec/1", "E-MAN-002", stamp_s=1.0))
            )
            self.assertFalse(
                e.ingest(Sample("failure", "pick_object", "/rec/1", "E-MAN-002", stamp_s=2.0))
            )
            e.ingest(Sample("demo", "pick_object", "/ep/1", stamp_s=3.0))
            with idx.open("a", encoding="utf-8") as f:
                f.write('{"source": "fail')  # 崩溃时写了半行
            e2 = DataEngine(idx)
            self.assertEqual(len(e2), 2)
            with self.assertRaises(ValueError):
                e2.ingest(Sample("unknown", "x", "/y"))

    def test_balance_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            e = DataEngine(Path(d) / "i.jsonl")
            for i in range(50):
                e.ingest(Sample("demo", "pick_object", f"/ep/{i}", stamp_s=float(i)))
            for i in range(3):
                e.ingest(
                    Sample("failure", "pick_object", f"/rec/{i}", "E-MAN-002", stamp_s=100.0 + i)
                )
            e.ingest(Sample("takeover", "place_on", "/rec/x", "E-MAN-005", stamp_s=200.0))
            m = e.select(skills=["pick_object"], per_bucket_cap=10, version="ds_test")
            self.assertEqual(m.per_bucket, {"pick_object|demo": 10, "pick_object|E-MAN-002": 3})
            demos = [s for s in m.samples if s.source == "demo"]
            self.assertEqual(min(s.stamp_s for s in demos), 40.0)  # 每桶取最新的
            m2 = e.select(skills=["pick_object"], per_bucket_cap=10, version="again")
            self.assertEqual(m.digest, m2.digest)  # 同样的数据 → 同样的哈希
            out = Path(d) / "m.json"
            m.save(out)
            self.assertIn("ds_test", out.read_text(encoding="utf-8"))
            self.assertEqual(e.stats()[0], ("pick_object|demo", 50))

    def test_ingest_flight_records(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            e = DataEngine(Path(d) / "i.jsonl")
            recs = [
                SimpleNamespace(
                    path="/fr/a",
                    meta={
                        "steps": [
                            ["navigate_to", "table", "reached"],
                            ["pick_object", "obj_1", "grasp_missed"],
                        ],
                        "explanation": {"code": "E-MAN-002"},
                    },
                ),
                SimpleNamespace(
                    path="/fr/b",
                    meta={"reason": "navigate_to: blocked", "explanation": {"code": "E-NAV-001"}},
                ),
            ]
            self.assertEqual(e.ingest_flight_records(recs, site="home"), 2)
            self.assertEqual(e.ingest_flight_records(recs), 0)
            skills = sorted(s.skill for s in e.samples())
            self.assertEqual(skills, ["navigate_to", "pick_object"])


if __name__ == "__main__":
    unittest.main()
