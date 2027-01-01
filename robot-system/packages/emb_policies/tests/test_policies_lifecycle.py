"""模型全链路（docs/history/model-lifecycle-plan.md）：蒸馏、量化、一致性、基准、模型包、评测门禁、漂移、影子模式。"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from emb_core.interfaces import PolicySpec
from emb_core.types import ActionChunk, Observation


def _data(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 6)).astype(np.float32)
    Y = np.column_stack(
        [np.sin(X[:, 0]) + X[:, 1] * X[:, 2], X[:, 3] ** 2 - X[:, 4], np.tanh(X[:, 5])]
    ).astype(np.float32)
    return X, Y


class DistillQuantizeParityTest(unittest.TestCase):
    def test_student_learns_quantizes_and_passes_parity(self) -> None:
        from emb_policies.distill import MLP
        from emb_policies.parity import ParityThresholds, check
        from emb_policies.quantize import QuantizedMLP, weight_error

        X, Y = _data()
        m = MLP((6, 64, 64, 3), seed=0)
        hist = m.fit(X[:500], Y[:500], epochs=80, lr=3e-3, val=(X[500:], Y[500:]))
        self.assertLess(hist["val"][-1], 0.05)
        self.assertLess(hist["val"][-1], hist["val"][0])
        with tempfile.TemporaryDirectory() as d:
            m.save(Path(d) / "m.npz")
            m2 = MLP.load(Path(d) / "m.npz")
            self.assertTrue(np.allclose(m(X[:5]), m2(X[:5]), atol=1e-6))
            q = QuantizedMLP.from_mlp(m, X[:200])
            q.save(str(Path(d) / "q.npz"))
            q2 = QuantizedMLP.load(str(Path(d) / "q.npz"))
            self.assertTrue(np.allclose(q(X[:5]), q2(X[:5])))
        self.assertLess(q.size_bytes(), sum(W.nbytes for W in m.W) / 3)
        rep = check(m, q, list(X[500:]), ParityThresholds(max_abs=0.2, mean_abs=0.03))
        self.assertTrue(rep.passed, rep.reasons)
        self.assertLess(weight_error(m.W[1]), 0.02)
        strict = check(m, q, list(X[500:]), ParityThresholds(max_abs=1e-6, mean_abs=1e-6))
        self.assertFalse(strict.passed)
        self.assertEqual(len(strict.per_dim_max), 3)

    def test_label_with_teacher_and_distilled_policy(self) -> None:
        from emb_policies.distill import MLP, DistilledPolicy, horizon_weights, label_with_teacher

        spec = PolicySpec(("a", "b"), horizon=3, dt_s=0.1)

        class Teacher:
            def reset(self) -> None:
                pass

            def act(self, obs: Observation) -> ActionChunk:
                f = obs.features["x"]
                return ActionChunk(obs.stamp_s, 0.1, np.tile([f[0], -f[1]], (3, 1)), ("a", "b"))

        rng = np.random.default_rng(0)
        obs = [Observation(float(i), features={"x": rng.uniform(-1, 1, 2)}) for i in range(300)]
        feat = lambda o: np.asarray(o.features["x"], np.float32)
        X, Y = label_with_teacher(Teacher(), obs, feat, 3)
        self.assertEqual(Y.shape, (300, 6))
        m = MLP((2, 32, 6))
        m.fit(X, Y, epochs=150, lr=5e-3, step_weights=horizon_weights(3, 2))
        pol = DistilledPolicy(m, spec, feat)
        ch = pol.act(Observation(0.0, features={"x": np.array([0.5, 0.2])}))
        self.assertEqual(np.asarray(ch.positions_rad).shape, (3, 2))
        self.assertAlmostEqual(float(ch.positions_rad[0][0]), 0.5, delta=0.1)


class BenchPackageGateTest(unittest.TestCase):
    def test_benchmark(self) -> None:
        from emb_policies.benchmark import run

        t = [0.0]

        def clock() -> float:
            t[0] += 0.001
            return t[0]

        rep = run(lambda: None, iterations=50, budget_s=0.01, clock=clock)
        self.assertTrue(rep.realtime_ok)
        self.assertAlmostEqual(rep.p50_s, 0.001, delta=1e-6)
        self.assertFalse(run(lambda: None, iterations=10, budget_s=0.001, clock=clock).realtime_ok)

    def test_model_package_sign_verify_tamper(self) -> None:
        from emb_policies.model_package import build, verify

        key = b"k" * 32
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "m.npz"
            model.write_bytes(b"weights")
            card = Path(d) / "card.json"
            card.write_text(
                json.dumps(
                    {"env": {"git_dirty": False}, "eval": {"rate": 0.9}, "parity": {"passed": True}}
                )
            )
            pkg = build(
                Path(d) / "p.embm",
                "pick",
                "pick",
                "1.0.0",
                "npz_mlp",
                model,
                {"horizon": 1},
                card,
                key,
            )
            ok, errs, man = verify(pkg, key)
            self.assertTrue(ok, errs)
            self.assertEqual(man["version"], "1.0.0")
            self.assertFalse(verify(pkg, b"x" * 32)[0])  # 错误密钥
            raw = bytearray(pkg.read_bytes())
            i = raw.find(b"weights")
            raw[i] = ord("W")
            (Path(d) / "bad.embm").write_bytes(bytes(raw))
            ok, errs, _ = verify(Path(d) / "bad.embm", key)
            self.assertFalse(ok)
            self.assertTrue(any("哈希" in e for e in errs))
            card.write_text(json.dumps({"env": {"git_dirty": True}, "eval": {}}))
            pkg2 = build(
                Path(d) / "p2.embm", "pick", "pick", "1.0.1", "npz_mlp", model, {}, card, key
            )
            ok, errs, _ = verify(pkg2, key)
            self.assertFalse(ok)
            self.assertTrue(any("不可复现" in e for e in errs))

    def test_eval_gate(self) -> None:
        from emb_policies.model_eval import EvalReport, gate

        base = EvalReport(45, 50, 0, replay_mean_err=0.02)
        # 门禁用 Wilson 下界（保守）：47/50 的下界 0.838 < 0.90 − 0.05，50 次评测不足以证明"不比基线差"——
        # 这正是门禁该拒绝的（样本太少）。200 次、188 成功（同样 94%）下界 0.90 才通过
        ok, why = gate(EvalReport(47, 50, 0, 0.021, p99_latency_s=0.05, period_s=0.2), base)
        self.assertFalse(ok)
        self.assertTrue(any("下界" in w for w in why))
        ok, why = gate(EvalReport(188, 200, 0, 0.021, p99_latency_s=0.05, period_s=0.2), base)
        self.assertTrue(ok, why)
        ok, why = gate(EvalReport(30, 50, 0), base)
        self.assertFalse(ok)
        ok, why = gate(EvalReport(49, 50, 1), base)
        self.assertTrue(any("安全事件" in w for w in why))
        ok, why = gate(EvalReport(49, 50, 0, p99_latency_s=0.19, period_s=0.2), None)
        self.assertTrue(any("延迟" in w for w in why))

    def test_train_card(self) -> None:
        from emb_policies.training import TrainCard, TrainSpec, card_digest

        spec = TrainSpec.from_dict(
            {"skill": "pick", "policy_type": "act", "dataset": "d.json", "dataset_digest": "ab"}
        )
        card = TrainCard(spec, "1.0", {"git_dirty": False})
        self.assertIn("没有离线评测结果", card.ready_for_registry())
        card.eval, card.artifact_sha256 = {"rate": 0.9}, "x"
        self.assertEqual(card.ready_for_registry(), [])
        with tempfile.TemporaryDirectory() as d:
            card.save(Path(d) / "c.json")
            self.assertEqual(card_digest(TrainCard.load(Path(d) / "c.json")), card_digest(card))
        with self.assertRaises(ValueError):
            TrainSpec.from_dict(
                {"skill": "pick", "policy_type": "gpt", "dataset": "d", "dataset_digest": "a"}
            )


class DriftShadowTest(unittest.TestCase):
    def test_psi_and_action_monitor(self) -> None:
        from emb_policies.drift import ActionMonitor, DriftMonitor, Reference, psi

        rng = np.random.default_rng(0)
        ref = Reference.from_samples(rng.normal(0, 1, (2000, 3)), names=("a", "b", "c"))
        self.assertTrue(np.all(psi(ref, rng.normal(0, 1, (1000, 3))) < 0.05))
        shifted = rng.normal(0, 1, (1000, 3))
        shifted[:, 1] += 1.5
        p = psi(ref, shifted)
        self.assertGreater(p[1], 0.25)
        dm = DriftMonitor(ref, window=200, every=200)
        ev = None
        for x in shifted[:200]:
            ev = dm.add(x) or ev
        assert ev is not None
        self.assertEqual((ev["feature"], ev["level"]), ("b", "alarm"))
        am = ActionMonitor.from_actions(rng.uniform(-1, 1, (1000, 2)))
        self.assertEqual(am.check(np.array([0.0, 0.0])), [])
        self.assertEqual(am.check(np.array([5.0, 0.0])), ["out_of_range", "jump"])
        self.assertIn("non_finite", am.check(np.array([np.nan, 0.0])))

    def test_shadow_never_changes_live_action(self) -> None:
        from emb_policies.shadow import ShadowRunner

        spec = PolicySpec(("j",), horizon=2, dt_s=0.1)

        class P:
            def __init__(self, v: float, boom: bool = False) -> None:
                self.v, self.boom, self.spec = v, boom, spec

            def reset(self) -> None:
                pass

            def act(self, obs: Observation) -> ActionChunk:
                if self.boom:
                    raise RuntimeError("candidate crashed")
                return ActionChunk(obs.stamp_s, 0.1, np.full((2, 1), self.v), ("j",))

        events: list[dict] = []
        sh = ShadowRunner(
            P(0.0), P(0.5), threshold=0.1, on_divergence=events.append, event_cooldown_s=0.0
        )
        for i in range(5):
            self.assertEqual(float(sh.act(Observation(float(i))).positions_rad[0][0]), 0.0)
            time.sleep(0.02)
        sh.drain()
        s = sh.stats.summary()
        self.assertGreater(s["n"], 0)
        self.assertEqual(s["divergence_rate"], 1.0)
        self.assertTrue(events and events[0]["kind"] == "shadow_divergence")
        sh.close()
        bad = ShadowRunner(P(0.0), P(0.0, boom=True))
        self.assertEqual(float(bad.act(Observation(0.0)).positions_rad[0][0]), 0.0)
        bad.drain()
        self.assertGreaterEqual(bad.stats.errors, 1)
        bad.close()


if __name__ == "__main__":
    unittest.main()
