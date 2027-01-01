"""数据闭环（docs/history/data-flywheel-plan.md）：触发器、环形缓冲、上传、索引、挖掘、自动标注、审核、血缘。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np


class TriggerTest(unittest.TestCase):
    def test_rules_cooldown_quota(self) -> None:
        from emb_data.triggers import TriggerEngine, rules_from_list

        clock = [1000.0]
        eng = TriggerEngine(
            rules_from_list(
                [
                    {
                        "name": "grasp",
                        "when": {
                            "kind": "task_finished",
                            "status": "failed",
                            "explanation.code": {"regex": "^E-MAN-"},
                        },
                        "priority": 3,
                        "cooldown_s": 10,
                        "daily_quota": 2,
                    },
                    {"name": "loc", "when": {"kind": "health", "conf": {"lt": 0.3}}, "priority": 2},
                ]
            ),
            clock=lambda: clock[0],
        )
        ev = {
            "kind": "task_finished",
            "status": "failed",
            "explanation": {"code": "E-MAN-002"},
            "t": 1000.0,
        }
        self.assertEqual([h.rule for h in eng.evaluate(ev)], ["grasp"])
        self.assertEqual(eng.evaluate(ev), [])  # 冷却
        clock[0] += 11
        self.assertEqual(len(eng.evaluate(ev)), 1)
        clock[0] += 11
        self.assertEqual(eng.evaluate(ev), [])  # 当日配额 2 已用完
        self.assertEqual(eng.suppressed["grasp"], 2)
        self.assertEqual(len(eng.evaluate({"kind": "health", "conf": 0.1})), 1)
        self.assertEqual(eng.evaluate({"kind": "health", "conf": "x"}), [])  # 类型不对不崩
        with self.assertRaises(ValueError):
            rules_from_list([{"name": "bad", "when": {"a": {"approx": 1}}}])
        with self.assertRaises(ValueError):
            rules_from_list([{"name": "bad", "when": {"a": 1}, "window_s": [5, 10]}])

    def test_default_trigger_file_loads(self) -> None:
        from emb_data.triggers import TriggerEngine

        root = Path(__file__).resolve().parents[3]
        eng = TriggerEngine.load(root / "configs" / "data" / "triggers.yaml")
        self.assertGreaterEqual(len(eng.rules), 5)
        hits = eng.evaluate({"kind": "state", "new": "fault"})
        self.assertEqual(hits[0].rule, "safety_fault")


class RingUploadCatalogTest(unittest.TestCase):
    def test_dump_upload_dedup_catalog(self) -> None:
        from emb_data.catalog import Catalog
        from emb_data.ring_buffer import RingBuffer
        from emb_data.triggers import Hit
        from emb_data.uploader import MemoryTransport, UploadQueue

        rb = RingBuffer(default_s=5.0)
        for k in range(100):
            t = k * 0.1
            rb.push("joints", t, [0.1 * k, 0.0])
            rb.push("image:head", t, np.zeros((4, 4, 3), np.uint8))
        self.assertLessEqual(rb.slice(0, 100, ["joints"])["joints"][0][0], 5.0)  # 超过 5 s 的已淘汰
        hit = Hit(
            "grasp",
            3,
            9.0,
            (-2.0, 0.5),
            (),
            {
                "kind": "task_finished",
                "status": "failed",
                "explanation": {"code": "E-MAN-002"},
                "reason": "pick: grasp_missed",
            },
        )
        with tempfile.TemporaryDirectory() as d:
            clip = rb.dump(hit, Path(d) / "clips", allow_images=False)
            assert clip is not None
            self.assertEqual(
                rb.dump(hit, Path(d) / "clips", allow_images=False), clip
            )  # 内容寻址：不重复写
            import json

            meta = json.loads((clip / "clip.json").read_text())["meta"]
            self.assertEqual(meta["streams"]["image:head"], {"skipped": "privacy"})
            tr = MemoryTransport(fail_chunks={1})
            q = UploadQueue(Path(d) / "q", tr, chunk_bytes=200)
            q.enqueue(clip, 3)
            self.assertEqual(q.run_once()["failed"], 1)  # 第 2 块失败
            self.assertEqual(q.run_once()["done"], 1)  # 断点续传
            q2 = UploadQueue(Path(d) / "q2", tr, chunk_bytes=200)
            q2.enqueue(clip, 3)
            self.assertEqual(q2.run_once()["dedup"], 1)  # 服务端已有
            cat = Catalog(Path(d) / "c.sqlite")
            dg = cat.ingest_clip_dir(clip)
            row = cat.get(dg)
            assert row is not None
            self.assertEqual(row["error_code"], "E-MAN-002")
            self.assertEqual(row["skill"], "pick")
            cat.add_tags(dg, ["red_cup", "kitchen"])
            self.assertEqual(len(cat.query(tags=["kitchen"])), 1)
            self.assertEqual(cat.query(where={"error_code": ["E-MAN-001"]}), [])
            with self.assertRaises(ValueError):
                cat.query(where={"1=1; DROP TABLE clips": 1})
            cat.close()

    def test_quota_defers_low_priority(self) -> None:
        from emb_data.uploader import MemoryTransport, UploadQueue

        with tempfile.TemporaryDirectory() as d:
            for name, _pr in (("a", 1), ("b", 5)):
                c = Path(d) / name
                c.mkdir()
                (c / "clip.json").write_text('{"meta": {}}')
                (c / "x.bin").write_bytes(b"x" * 3000)
            q = UploadQueue(Path(d) / "q", MemoryTransport(), daily_quota_mb=0.000001)
            q._add_usage(10)  # 配额已用完
            q.enqueue(Path(d) / "a", 1)
            q.enqueue(Path(d) / "b", 5)
            st = q.run_once()
            self.assertEqual((st["deferred"], st["done"]), (1, 1))  # 只传高优先级


class LabelMineReviewLineageTest(unittest.TestCase):
    def test_autolabel(self) -> None:
        from emb_data.autolabel import gripper_keyframes, label_events

        t = np.arange(0, 6, 0.1)
        g = np.where((t > 2) & (t < 4), 0.0, 1.0)
        kf = gripper_keyframes(t, g)
        self.assertEqual([k["kind"] for k in kf], ["grasp", "release"])
        lab = label_events(
            [
                {"kind": "task_started", "instruction": "把杯子放到柜台上"},
                {"kind": "task_finished", "status": "failed", "explanation": {"code": "E-MAN-002"}},
            ]
        )
        self.assertEqual(
            (lab.outcome, lab.error_code, lab.confidence), ("failed", "E-MAN-002", 0.95)
        )
        joints = [(float(ti), [0.0, float(gi)]) for ti, gi in zip(t, g)]
        lab2 = label_events([], joints, gripper_index=1)
        self.assertEqual((lab2.outcome, lab2.confidence), ("succeeded", 0.6))
        lab3 = label_events(
            [
                {"kind": "recovery", "name": "drop_detected"},
                {"kind": "task_finished", "status": "succeeded"},
            ]
        )
        self.assertEqual(lab3.confidence, 0.3)

    def test_mining(self) -> None:
        from emb_data.mining import collection_tasks, coverage_gaps, select_for_training

        rows = [
            {
                "digest": f"d{i}",
                "skill": "pick",
                "site": "A",
                "outcome": "succeeded",
                "error_code": "",
            }
            for i in range(30)
        ]
        rows += [
            {
                "digest": f"f{i}",
                "skill": "pick",
                "site": "B",
                "outcome": "failed",
                "error_code": "E-MAN-002",
                "label_conf": 0.9,
            }
            for i in range(3)
        ]
        gaps = coverage_gaps(rows, ["skill", "site"], 20, {"site": ["A", "B"]})
        self.assertEqual(gaps[0].cell, ("pick", "B"))
        self.assertIn("site=B", collection_tasks(gaps, ["skill", "site"])[0]["text"])
        chosen = select_for_training(rows, per_bucket_cap=5, replay_fraction=0.5)
        self.assertTrue({"f0", "f1", "f2"} <= set(chosen))
        self.assertEqual(
            chosen, select_for_training(rows, per_bucket_cap=5, replay_fraction=0.5)
        )  # 确定性

    def test_similar(self) -> None:
        from emb_data.catalog import Catalog
        from emb_data.mining import similar

        with tempfile.TemporaryDirectory() as d:
            cat = Catalog(Path(d) / "c.sqlite")
            for i, v in enumerate([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0]]):
                cat.upsert(f"c{i}", t_event=float(i))
                cat.set_embedding(f"c{i}", v)
            self.assertEqual(similar(cat, "c0", 1)[0][0], "c1")
            cat.close()

    def test_review_consensus_and_conflict(self) -> None:
        from emb_data.review import ReviewQueue

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            rq = ReviewQueue(p)
            rq.enqueue("a", {"outcome": "unknown"}, "低置信")
            rq.enqueue("b", {"outcome": "unknown"}, "低置信")
            self.assertEqual(rq.next_for("alice").digest, "a")  # type: ignore[union-attr]
            rq.submit("a", "alice", {"outcome": "failed", "error_code": "E-MAN-002"})
            rq.submit("a", "bob", {"outcome": "failed", "error_code": "E-MAN-002"})
            self.assertEqual(rq.items["a"].state, "done")
            rq.submit("b", "alice", {"outcome": "failed", "error_code": "E-MAN-002"})
            rq.submit("b", "bob", {"outcome": "succeeded", "error_code": ""})
            self.assertEqual(rq.items["b"].state, "conflict")
            self.assertEqual(rq.next_for("carol").digest, "b")  # type: ignore[union-attr]   冲突优先给第三人
            rq.submit("b", "carol", {"outcome": "failed", "error_code": "E-MAN-002"})
            self.assertEqual(rq.items["b"].state, "done")
            self.assertEqual(ReviewQueue(p).stats(), {"done": 2})  # 重放恢复
            self.assertEqual(ReviewQueue(p, guideline_version="v2").outdated("v2"), ["a", "b"])

    def test_lineage(self) -> None:
        from emb_data.lineage import Lineage, affected_by_deletion, dataset_diff

        with tempfile.TemporaryDirectory() as d:
            lin = Lineage(Path(d) / "l.jsonl")
            a = lin.register_dataset("pick@v1", ["c1", "c2"])
            b = lin.register_dataset("pick@v2", ["c2", "c3"])
            lin.link(b, "model:pick@1.2", "trained_on")
            lin.link("model:pick@1.2", "deploy:robot01@t", "deployed")
            self.assertEqual(
                affected_by_deletion(lin, ["c3"]),
                {"datasets": ["dataset:pick@v2"], "models": ["model:pick@1.2"]},
            )
            self.assertIn("clip:c3", lin.upstream("deploy:robot01@t"))
            diff = dataset_diff(lin, a, b)
            self.assertEqual((diff["added"], diff["removed"], diff["kept"]), (["c3"], ["c1"], 1))
            self.assertEqual(len(Lineage(Path(d) / "l.jsonl").clips_of(b)), 2)  # 持久化
            with self.assertRaises(ValueError):
                lin.link("c1", "dataset:x", "contains")


if __name__ == "__main__":
    unittest.main()
