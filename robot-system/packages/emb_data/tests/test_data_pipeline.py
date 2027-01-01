from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_core.clock import SimClock
from emb_core.errors import ConfigError, ValidationError
from emb_data import (
    Episode,
    EpisodeMeta,
    EpisodeRecorder,
    check_episode,
    check_no_leakage,
    coverage,
    iter_episode_dirs,
    read_episode,
    split_by_group,
    write_episode,
)
from emb_hal import RobotAssembly, SimArm, SimCamera
from emb_policies import GoalReachPolicy
from emb_safety import JointLimitFilter, SafetyChain
from emb_skills import ControlLoop, LoopConfig


def meta(eid: str = "ep_000", n: int = 0, **kw: object) -> EpisodeMeta:
    base = dict(
        episode_id=eid,
        task="pick the cube",
        robot="sim",
        fps=30.0,
        num_frames=n,
        success=True,
        object_id="cube",
        position_id="p1",
        operator="tester",
    )
    base.update(kw)
    return EpisodeMeta(**base)  # type: ignore[arg-type]


def synthetic(n: int = 60, fps: float = 30.0, **meta_kw: object) -> Episode:
    t = np.arange(n) / fps
    q = np.stack([np.sin(t), np.cos(t)], axis=1) * 0.5
    imgs = np.full((n, 8, 8, 3), 120, dtype=np.uint8)
    return Episode(
        meta=meta(n=n, cameras=("wrist",), **meta_kw),
        timestamp_s=t,
        states={"main": q},
        action=q.copy(),
        action_stamp_s=t.copy(),
        images={"wrist": imgs},
        image_stamps_s={"wrist": t.copy()},
    )


class TestSchema(unittest.TestCase):
    def test_roundtrip_and_validation(self) -> None:
        m = meta(tags=("a",), calibration={"cam.yaml": "abc"})
        self.assertEqual(EpisodeMeta.from_dict(m.to_dict()), m)
        with self.assertRaises(ValidationError):
            meta(eid="bad id/")
        with self.assertRaises(ValidationError):
            meta(lighting="moon")
        with self.assertRaises(ValidationError):
            EpisodeMeta.from_dict({**m.to_dict(), "unknown": 1})
        with self.assertRaises(ValidationError):
            EpisodeMeta.from_dict({**m.to_dict(), "schema_version": 2})


class TestStorage(unittest.TestCase):
    def test_write_read_atomic(self) -> None:
        ep = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            path = write_episode(tmp, ep)
            self.assertFalse((Path(tmp) / "ep_000.tmp").exists())
            back = read_episode(path)
            np.testing.assert_allclose(back.action, ep.action)
            np.testing.assert_array_equal(back.images["wrist"], ep.images["wrist"])
            with self.assertRaises(ConfigError):
                write_episode(tmp, ep)
            (Path(tmp) / "half.tmp").mkdir()  # 模拟中断残留
            self.assertEqual([d.name for d in iter_episode_dirs(tmp)], ["ep_000"])

    def test_recorder_in_control_loop(self) -> None:
        clock = SimClock()
        robot = RobotAssembly(
            arms={"main": SimArm(num_joints=2, clock=clock)},
            cameras={"wrist": SimCamera(name="wrist", clock=clock, width=16, height=12)},
        )
        robot.connect()
        loop = ControlLoop(
            robot,
            GoalReachPolicy(("main/j1", "main/j2")),
            {"main": SafetyChain([JointLimitFilter([-1, -1], [1, 1])])},
            clock,
            LoopConfig(timeout_s=1.0),
        )
        rec = EpisodeRecorder(action_arms=("main",))
        loop.run(obs_hook=lambda o: o.with_features(goal_q_rad=[0.3, 0.3]), record_hook=rec.record)
        self.assertGreater(rec.num_frames, 20)
        with tempfile.TemporaryDirectory() as tmp:
            ep = read_episode(rec.save(tmp, meta()))
            self.assertEqual(ep.meta.num_frames, rec.num_frames)
            self.assertEqual(ep.meta.cameras, ("wrist",))
            self.assertEqual(ep.images["wrist"].shape[1:], (12, 16, 3))
            self.assertTrue(check_episode(ep).ok, check_episode(ep).issues)


class TestQuality(unittest.TestCase):
    def test_clean_episode_passes(self) -> None:
        self.assertTrue(check_episode(synthetic()).ok)

    def test_detects_problems(self) -> None:
        ep = synthetic()
        ep.timestamp_s = ep.timestamp_s.copy()
        ep.timestamp_s[30:] += 0.5  # 丢了约 15 帧
        ep.states["main"] = ep.states["main"].copy()
        ep.states["main"][10, 0] += 1.0  # 关节突变
        ep.images["wrist"] = np.zeros_like(ep.images["wrist"])  # 全黑
        rep = check_episode(ep)
        codes = {i.code for i in rep.issues}
        self.assertFalse(rep.ok)
        self.assertTrue({"dropped_frames", "joint_jump", "too_dark", "camera_lag"} <= codes, codes)

    def test_idle_and_meta(self) -> None:
        ep = synthetic(n=200, operator="")
        ep.states["main"] = np.zeros_like(ep.states["main"])
        codes = {i.code for i in check_episode(ep).issues}
        self.assertIn("idle", codes)
        self.assertIn("meta_incomplete", codes)


class TestSplits(unittest.TestCase):
    def metas(self) -> list[EpisodeMeta]:
        out = []
        i = 0
        for obj in ("cup", "cube", "ball", "toy"):
            for pos in ("p1", "p2", "p3", "p4", "p5"):
                for rep in range(3):
                    out.append(
                        meta(
                            eid=f"ep{i:03d}",
                            object_id=obj,
                            position_id=pos,
                            success=rep != 2 or obj != "cup",
                        )
                    )
                    i += 1
        return out

    def test_no_leakage_and_unseen(self) -> None:
        ms = self.metas()
        split = split_by_group(ms, val_fraction=0.3, unseen_objects=["toy"], seed=3)
        self.assertEqual(check_no_leakage(ms, split), [])
        by_id = {m.episode_id: m for m in ms}
        self.assertTrue(all(by_id[e].object_id == "toy" for e in split.test))
        self.assertEqual(len(split.excluded), 5)  # cup 的失败示教
        self.assertEqual(
            len(split.train) + len(split.val) + len(split.test) + len(split.excluded), len(ms)
        )
        self.assertGreater(len(split.val), 0)
        self.assertEqual(split.to_dict(), split_by_group(ms, 0.3, ["toy"], seed=3).to_dict())

    def test_leak_detector(self) -> None:
        ms = self.metas()[:3]
        from emb_data import Split

        bad = Split(train=[ms[0].episode_id], val=[ms[1].episode_id])
        self.assertEqual(len(check_no_leakage(ms, bad)), 1)

    def test_coverage(self) -> None:
        cov = coverage(self.metas())
        self.assertEqual(cov.by_object["cube"], 15)
        self.assertEqual(cov.failures, 5)
        self.assertEqual(cov.missing_cells(["cube", "mug"], ["p1"]), [("mug", "p1")])
        self.assertIn("| cube |", cov.render_markdown())


if __name__ == "__main__":
    unittest.main()
