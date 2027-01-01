from __future__ import annotations

import unittest

import numpy as np

from emb_core.clock import SimClock
from emb_core.errors import ConfigError, ValidationError
from emb_core.interfaces import Policy
from emb_core.registry import BuildContext, Registry
from emb_core.testing.contracts import PolicyContract
from emb_core.types import ActionChunk, JointState, Observation
from emb_hal import SimArm
from emb_inference import PolicyServer
from emb_policies import (
    ChunkExecutor,
    GoalReachPolicy,
    HoldPolicy,
    LeaderFollowerPolicy,
    Normalizer,
    RemotePolicy,
    ReplayPolicy,
    interpolate,
)
from emb_policies.plugins import register

NAMES = ("main/j1", "main/j2")


def obs(q: list[float], t: float = 0.0, goal: list[float] | None = None) -> Observation:
    features = {"goal_q_rad": goal} if goal is not None else {}
    return Observation(
        stamp_s=t,
        joints={"main": JointState(names=("j1", "j2"), position_rad=q, stamp_s=t)},
        features=features,
    )


def chunk(t: float, rows: list[list[float]], dt: float = 0.1) -> ActionChunk:
    names = tuple(f"d{i}" for i in range(len(rows[0])))
    return ActionChunk(t, dt, np.array(rows), names)


class TestInterpolate(unittest.TestCase):
    def test_linear_and_clamped(self) -> None:
        c = chunk(1.0, [[0.0], [1.0], [3.0]])
        self.assertAlmostEqual(float(interpolate(c, 0.5)[0]), 0.0)
        self.assertAlmostEqual(float(interpolate(c, 1.05)[0]), 0.5)
        self.assertAlmostEqual(float(interpolate(c, 1.15)[0]), 2.0)
        self.assertAlmostEqual(float(interpolate(c, 9.0)[0]), 3.0)


class TestExecutor(unittest.TestCase):
    def test_latest_uses_newest(self) -> None:
        ex = ChunkExecutor("latest")
        ex.push(chunk(0.0, [[0.0], [1.0]]))
        ex.push(chunk(0.05, [[5.0], [5.0]]))
        self.assertAlmostEqual(float(ex.action_at(0.06)[0]), 5.0)

    def test_ensemble_weights(self) -> None:
        ex = ChunkExecutor("ensemble", ensemble_k=0.0)
        ex.push(chunk(0.0, [[0.0], [0.0], [0.0]]))
        ex.push(chunk(0.1, [[2.0], [2.0], [2.0]]))
        self.assertAlmostEqual(float(ex.action_at(0.15)[0]), 1.0)
        ex_k = ChunkExecutor("ensemble", ensemble_k=1.0)
        ex_k.push(chunk(0.0, [[0.0], [0.0], [0.0]]))
        ex_k.push(chunk(0.1, [[2.0], [2.0], [2.0]]))
        w = np.exp(-np.arange(2.0))
        w /= w.sum()
        self.assertAlmostEqual(float(ex_k.action_at(0.15)[0]), float(w[1] * 2.0))

    def test_stale_and_errors(self) -> None:
        ex = ChunkExecutor()
        with self.assertRaises(ValidationError):
            ex.action_at(0.0)
        ex.push(chunk(0.0, [[0.0], [1.0]]))
        self.assertFalse(ex.is_stale(0.1))
        self.assertTrue(ex.is_stale(0.2))
        with self.assertRaises(ValidationError):
            ex.push(chunk(0.0, [[0.0, 1.0]]))

    def test_time_must_not_go_back(self) -> None:
        ex = ChunkExecutor("ensemble")
        ex.push(chunk(1.0, [[0.0]]))
        with self.assertRaises(ValidationError):
            ex.push(chunk(0.5, [[0.0]]))


class TestNormalizer(unittest.TestCase):
    def test_roundtrip_and_eps(self) -> None:
        n = Normalizer([1.0, 2.0], [2.0, 0.0], eps=1e-3)
        x = np.array([[3.0, 2.5]])
        np.testing.assert_allclose(n.normalize(x), [[1.0, 500.0]])
        np.testing.assert_allclose(n.denormalize(n.normalize(x)), x)
        self.assertEqual(Normalizer.from_dict(n.to_dict()).dim, 2)

    def test_fit(self) -> None:
        n = Normalizer.fit(np.array([[0.0], [2.0]]))
        np.testing.assert_allclose(n.mean, [1.0])
        np.testing.assert_allclose(n.std, [1.0])


class TestGoalReachContract(PolicyContract, unittest.TestCase):
    def make_policy(self) -> Policy:
        return GoalReachPolicy(NAMES, horizon=4, dt_s=0.1)

    def make_observation(self) -> Observation:
        return obs([0.0, 0.0], 1.0, goal=[1.0, -1.0])


class TestHoldContract(PolicyContract, unittest.TestCase):
    def make_policy(self) -> Policy:
        return HoldPolicy(NAMES, horizon=2)

    def make_observation(self) -> Observation:
        return obs([0.3, 0.1], 2.0)


class TestReplayContract(PolicyContract, unittest.TestCase):
    def make_policy(self) -> Policy:
        return ReplayPolicy(NAMES, np.linspace([0, 0], [1, 1], 20), dt_s=0.1, horizon=5)

    def make_observation(self) -> Observation:
        return obs([0.0, 0.0], 0.0)


class TestScripted(unittest.TestCase):
    def test_goal_reach_converges_and_limits_step(self) -> None:
        p = GoalReachPolicy(NAMES, gain=1.0, max_step_rad=0.1, horizon=3)
        c = p.act(obs([0.0, 0.0], goal=[1.0, 0.05]))
        np.testing.assert_allclose(c.positions_rad[:, 0], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(c.positions_rad[:, 1], [0.05, 0.05, 0.05])

    def test_goal_missing(self) -> None:
        with self.assertRaises(ValidationError):
            GoalReachPolicy(NAMES).act(obs([0.0, 0.0]))

    def test_replay_follows_time(self) -> None:
        actions = np.arange(10.0).reshape(5, 2)
        p = ReplayPolicy(NAMES, actions, dt_s=0.1, horizon=2)
        p.reset()
        self.assertEqual(p.act(obs([0, 0], 0.0)).positions_rad[0, 0], 0.0)
        self.assertEqual(p.act(obs([0, 0], 0.2)).positions_rad[0, 0], 4.0)
        self.assertEqual(p.act(obs([0, 0], 5.0)).positions_rad[1, 0], 8.0)


class TestTeleop(unittest.TestCase):
    def test_follows_leader(self) -> None:
        clock = SimClock()
        leader = SimArm(name="leader", num_joints=2, clock=clock, initial_position_rad=[0.2, -0.3])
        p = LeaderFollowerPolicy(leader, NAMES, scale=[1.0, -1.0])
        p.reset()
        np.testing.assert_allclose(p.act(obs([0, 0])).positions_rad[0], [0.2, 0.3])

    def test_dimension_mismatch(self) -> None:
        with self.assertRaises(ValidationError):
            LeaderFollowerPolicy(SimArm(num_joints=3, clock=SimClock()), NAMES)


class TestRemote(unittest.TestCase):
    def test_remote_matches_local(self) -> None:
        local = GoalReachPolicy(NAMES, horizon=3)
        with PolicyServer(local, port=0) as server:
            _, port = server.address
            remote = RemotePolicy(port=port)
            self.assertEqual(remote.spec.horizon, 3)
            remote.reset()
            o = obs([0.0, 0.0], 1.0, goal=[1.0, 1.0])
            np.testing.assert_allclose(remote.act(o).positions_rad, local.act(o).positions_rad)
            remote.close()


class TestPlugins(unittest.TestCase):
    def test_action_names_from_context(self) -> None:
        reg = Registry()
        register(reg)
        ctx = BuildContext(registry=reg, extras={"action_names": NAMES})
        p = reg.create("policy", {"type": "goal_reach", "horizon": 2}, ctx)
        self.assertEqual(p.spec.action_names, NAMES)
        with self.assertRaises(ConfigError):
            reg.create("policy", {"type": "hold"}, BuildContext(registry=reg))


if __name__ == "__main__":
    unittest.main()
