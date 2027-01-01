from __future__ import annotations

import unittest

import numpy as np

from emb_core.clock import SimClock
from emb_core.errors import ConfigError, ValidationError
from emb_core.interfaces import PolicySpec, SkillStatus
from emb_core.types import ActionChunk, Observation
from emb_hal import RobotAssembly, SimArm, SimBase
from emb_policies import GoalReachPolicy
from emb_safety import EffortGuard, JointLimitFilter, SafetyChain, VelocityLimitFilter
from emb_skills import BaseMoveSkill, ControlLoop, JointMoveSkill, LoopConfig, PolicySkill

NAMES = ("main/j1", "main/j2")
GOAL = np.array([0.6, -0.4])


def robot(clock: SimClock, **arm_kwargs: object) -> RobotAssembly:
    arm = SimArm(name="main", num_joints=2, clock=clock, max_velocity_rad_s=3.0, **arm_kwargs)  # type: ignore[arg-type]
    return RobotAssembly(arms={"main": arm}, base=SimBase(clock=clock, command_timeout_s=1.0))


def safety(period_s: float = 1 / 30) -> dict[str, SafetyChain]:
    return {
        "main": SafetyChain(
            [
                JointLimitFilter([-1.0, -1.0], [1.0, 1.0], 0.05),
                VelocityLimitFilter([2.0, 2.0], period_s),
            ]
        )
    }


def with_goal(goal: np.ndarray) -> object:
    return lambda obs: obs.with_features(goal_q_rad=goal)


class TestControlLoop(unittest.TestCase):
    def test_reaches_goal_and_records(self) -> None:
        clock = SimClock()
        r = robot(clock)
        r.connect()
        loop = ControlLoop(
            r,
            GoalReachPolicy(NAMES, gain=0.5, horizon=5, dt_s=0.1),
            safety(),
            clock,
            LoopConfig(timeout_s=5.0),
        )
        recorded: list[int] = []

        def done(obs: Observation, _: int):  # type: ignore[no-untyped-def]
            from emb_skills import StepVerdict

            err = np.max(np.abs(obs.joint().position_rad - GOAL))
            return StepVerdict(SkillStatus.SUCCEEDED, "ok") if err < 0.02 else None

        result = loop.run(
            obs_hook=with_goal(GOAL), step_hook=done, record_hook=lambda o, c: recorded.append(1)
        )  # type: ignore[arg-type]
        self.assertEqual(result.status, SkillStatus.SUCCEEDED)
        self.assertEqual(len(recorded), result.steps)
        self.assertGreater(len(result.inference_latencies_s), 1)
        self.assertLess(result.duration_s, 5.0)

    def test_timeout(self) -> None:
        clock = SimClock()
        r = robot(clock)
        r.connect()
        loop = ControlLoop(r, GoalReachPolicy(NAMES), safety(), clock, LoopConfig(timeout_s=0.5))
        result = loop.run(obs_hook=with_goal(GOAL))  # type: ignore[arg-type]
        self.assertEqual(result.status, SkillStatus.FAILED)
        self.assertEqual(result.reason, "timeout")
        self.assertAlmostEqual(result.duration_s, 0.5, delta=0.05)

    def test_joint_limit_clamps_goal(self) -> None:
        clock = SimClock()
        r = robot(clock)
        r.connect()
        loop = ControlLoop(
            r, GoalReachPolicy(NAMES, gain=1.0), safety(), clock, LoopConfig(timeout_s=3.0)
        )
        result = loop.run(obs_hook=with_goal(np.array([3.0, 0.0])))  # type: ignore[arg-type]
        self.assertGreater(result.safety_clamped, 0)
        self.assertIn("joint_limit", result.safety_reasons)
        self.assertLessEqual(float(r.arms["main"].read_state().position_rad[0]), 0.95 + 1e-9)

    def test_estop_aborts_and_holds(self) -> None:
        clock = SimClock()
        r = robot(clock, effort_per_rad_nm=10.0)
        r.connect()
        chains = {"main": SafetyChain([EffortGuard([1.0, 1.0])])}
        loop = ControlLoop(
            r,
            GoalReachPolicy(NAMES, gain=1.0, max_step_rad=0.5),
            chains,
            clock,
            LoopConfig(timeout_s=3.0),
        )
        result = loop.run(obs_hook=with_goal(np.array([0.9, 0.9])))  # type: ignore[arg-type]
        self.assertEqual(result.status, SkillStatus.ABORTED)
        self.assertTrue(result.reason.startswith("safety_estop"))
        self.assertTrue(chains["main"].latched)
        q = r.arms["main"].read_state().position_rad.copy()
        clock.advance_s(1.0)
        np.testing.assert_allclose(r.arms["main"].read_state().position_rad, q, atol=1e-9)

    def test_requires_safety_for_every_arm(self) -> None:
        clock = SimClock()
        with self.assertRaises(ConfigError):
            ControlLoop(robot(clock), GoalReachPolicy(NAMES), {}, clock, LoopConfig())

    def test_rejects_unmatched_policy(self) -> None:
        clock = SimClock()
        with self.assertRaises(ValidationError):
            ControlLoop(robot(clock), GoalReachPolicy(("other/j1",)), safety(), clock, LoopConfig())

    def test_stale_action_aborts(self) -> None:
        class Lagging:
            """每次返回的动作块都比观测晚 lag_s，模拟远程推理结果过期。"""

            def __init__(self, lag_s: float, backwards_on_second: bool = False) -> None:
                self.lag_s = lag_s
                self.backwards = backwards_on_second
                self.calls = 0

            @property
            def spec(self) -> PolicySpec:
                return PolicySpec(NAMES, horizon=1, dt_s=0.1)

            def reset(self) -> None:
                self.calls = 0

            def act(self, obs: Observation) -> ActionChunk:
                self.calls += 1
                stamp = obs.stamp_s - self.lag_s
                if self.backwards and self.calls == 2:
                    stamp -= 10.0
                return ActionChunk(stamp, 0.1, obs.joint().position_rad, NAMES)

        clock = SimClock()
        r = robot(clock)
        r.connect()
        cfg = LoopConfig(policy_period_s=0.1, timeout_s=2.0, max_action_age_s=0.5)
        result = ControlLoop(r, Lagging(lag_s=1.0), safety(), clock, cfg).run()
        self.assertEqual(result.status, SkillStatus.ABORTED)
        self.assertEqual(result.reason, "stale_action")

        # 轻微滞后（小于阈值）不应中止
        result = ControlLoop(r, Lagging(lag_s=0.2), safety(), clock, cfg).run()
        self.assertEqual(result.reason, "timeout")

        # 动作块时间戳倒退由执行器拒绝
        with self.assertRaises(ValidationError):
            ControlLoop(r, Lagging(0.0, backwards_on_second=True), safety(), clock, cfg).run()

    def test_hold_between_policy_calls_is_not_stale(self) -> None:
        # horizon=1、策略周期 0.2 s：两次推理之间执行器保持最后动作，不应被判为过期
        clock = SimClock()
        r = robot(clock)
        r.connect()
        cfg = LoopConfig(policy_period_s=0.2, timeout_s=1.0)
        policy = GoalReachPolicy(NAMES, horizon=1, dt_s=1 / 30)
        result = ControlLoop(r, policy, safety(), clock, cfg).run(obs_hook=with_goal(GOAL))  # type: ignore[arg-type]
        self.assertEqual(result.reason, "timeout")


class TestSkills(unittest.TestCase):
    def test_joint_move(self) -> None:
        clock = SimClock()
        r = robot(clock)
        r.connect()
        skill = JointMoveSkill(r, safety(), clock, LoopConfig(timeout_s=5.0))
        result = skill.execute({"q_rad": [0.3, 0.2]})
        self.assertTrue(result.ok)
        np.testing.assert_allclose(r.arms["main"].read_state().position_rad, [0.3, 0.2], atol=0.03)

    def test_policy_skill(self) -> None:
        clock = SimClock()
        r = robot(clock)
        r.connect()
        skill = PolicySkill(
            "reach",
            r,
            GoalReachPolicy(NAMES, gain=0.5),
            safety(),
            clock,
            LoopConfig(timeout_s=5.0),
            success=lambda obs: bool(np.max(np.abs(obs.joint().position_rad - GOAL)) < 0.02),
            features=lambda args: {"goal_q_rad": np.asarray(args["goal"])},
        )
        self.assertTrue(skill.execute({"goal": GOAL}).ok)

    def test_base_move(self) -> None:
        clock = SimClock()
        r = robot(clock)
        r.connect()
        result = BaseMoveSkill(r, clock, timeout_s=30.0).execute({"dx_m": 0.5, "dyaw_rad": 0.5})
        self.assertTrue(result.ok, result.reason)
        pose = r.base.read_state().pose  # type: ignore[union-attr]
        self.assertAlmostEqual(pose.yaw_rad, 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
