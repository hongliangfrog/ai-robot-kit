"""运动学场景上的抓取放置：场景规则、任务判定、脚本专家、恢复、落地指标、回放。"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from emb_apps.build import build_session
from emb_core.config import load_experiment
from emb_core.interfaces import SimScene, SkillStatus
from emb_data.episode import EpisodeRecorder
from emb_data.schema import EpisodeMeta
from emb_eval import EvalRunner, summarize
from emb_eval.human_task import HumanJudgedTask
from emb_eval.replay import replay
from emb_eval.report import deployment_metrics
from emb_eval.runner import TrialResult
from emb_policies import ReplayPolicy
from emb_skills import ControlLoop

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"


def session(name: str, *overrides: str):  # type: ignore[no-untyped-def]
    cfg = load_experiment(name, config_root=CONFIGS, overrides=list(overrides))
    return build_session(cfg, CONFIGS, with_policy=True, with_task=True)


class TestKinematicScene(unittest.TestCase):
    def test_scene_exposed_only_via_extras(self) -> None:
        s = session("sim_pick_place_expert")
        scene = s.extras["scene"]
        self.assertIsInstance(scene, SimScene)
        s.robot.connect()
        obs = s.robot.read_observation()
        # ADR-0016：观测中没有任何物体真值
        self.assertEqual(set(obs.features), set())
        self.assertNotIn("cube", str(list(obs.images)))
        s.close()

    def test_grasp_attach_and_release(self) -> None:
        s = session("sim_pick_place_expert")
        scene = s.extras["scene"]
        arm = s.robot.arms["main"]
        s.robot.connect()
        # 把 TCP 放到方块上：用逆运动学求一个位形
        from emb_core.geometry import Transform
        from emb_core.ik import IKOptions, solve_ik

        cube = scene.object_pose("cube")[:3, 3]
        q0 = np.asarray(arm.read_state().position_rad)
        r = solve_ik(
            scene.chain, Transform(np.eye(3), cube), q0[:5], options=IKOptions(position_only=True)
        )
        self.assertTrue(r.success)
        q = np.append(r.q_rad, 0.0)  # 闭合夹爪
        arm.set_position(q)
        arm.read_state()
        self.assertEqual(scene.attached, "cube")
        q[5] = 1.0
        arm.set_position(q)
        arm.read_state()
        self.assertIsNone(scene.attached)
        s.close()


class TestExpertPickPlace(unittest.TestCase):
    def test_expert_succeeds_on_protocol(self) -> None:
        s = session("sim_pick_place_expert", "task.protocol.trials_per_condition=2")
        s.robot.connect()
        run = EvalRunner(
            s.robot, s.policy, s.safety, s.task, s.clock, s.loop, s.protocol, auto_reset_safety=True
        ).run()  # type: ignore[arg-type]
        s.close()
        report = summarize(run.results, s.name, s.protocol.fingerprint(), run.planned_trials)  # type: ignore[union-attr]
        # 专家是上限参考：见过位置必须全部成功
        seen = report.condition("seen_center")
        assert seen is not None
        self.assertEqual(
            seen.success.successes, seen.success.trials, [r.reason for r in run.results]
        )
        self.assertIn("deployment", report.metadata)

    def test_recording_expert_demo_and_replay(self) -> None:
        s = session("sim_pick_place_expert")
        s.robot.connect()
        loop = ControlLoop(s.robot, s.policy, s.safety, s.clock, s.loop)  # type: ignore[arg-type]
        trial = s.protocol.trials()[0]  # type: ignore[union-attr]
        s.task.reset(s.robot, np.random.default_rng(0), trial.condition.params)  # type: ignore[union-attr]
        rec = EpisodeRecorder(action_arms=("main",))
        t0 = s.clock.now_s()
        result = loop.run(
            obs_hook=s.task.augment,  # type: ignore[union-attr]
            step_hook=lambda o, _: s.task.check(o, s.clock.now_s() - t0),  # type: ignore[union-attr]
            record_hook=rec.record,
        )
        self.assertEqual(result.status, SkillStatus.SUCCEEDED, result.reason)
        ep = rec.to_episode(
            EpisodeMeta(
                episode_id="demo0",
                task="pick",
                robot="sim",
                fps=30.0,
                num_frames=0,
                success=True,
                action_names=s.robot.action_names,
            )
        )
        s.close()
        # 回放：用录制动作本身作为策略，误差应接近 0
        policy = ReplayPolicy(s.robot.action_names, ep.action, dt_s=1 / 30, horizon=1)
        r = replay(policy, ep, {"main": s.robot.arms["main"].joint_names}, policy_period_s=1 / 30)
        self.assertLess(r.stats["max_error_rad"], 0.05)
        self.assertIsNone(r.first_divergence)


class TestRecovery(unittest.TestCase):
    def test_slip_is_detected_and_retried(self) -> None:
        s = session("sim_pick_place_recovery", "task.protocol.trials_per_condition=1")
        s.robot.connect()
        run = EvalRunner(
            s.robot, s.policy, s.safety, s.task, s.clock, s.loop, s.protocol, auto_reset_safety=True
        ).run()  # type: ignore[arg-type]
        s.close()
        by = {r.condition: r for r in run.results}
        self.assertTrue(by["no_perturbation"].success, by["no_perturbation"].reason)
        self.assertEqual(by["no_perturbation"].info["recovery_attempts"], 0)
        self.assertGreaterEqual(by["grasp_slip"].info["perturbations_applied"], 1)
        m = deployment_metrics(run.results)
        self.assertIn("recovery_rate", m)


class TestDeploymentMetricsAndHuman(unittest.TestCase):
    def test_metrics(self) -> None:
        rs = [
            TrialResult(0, "a", 0, 0, "succeeded", "ok", 2.0, 10),
            TrialResult(
                1,
                "a",
                1,
                0,
                "aborted",
                "intervention:stuck",
                5.0,
                10,
                info={"intervention_reason": "stuck"},
            ),
            TrialResult(2, "a", 2, 0, "succeeded", "ok", 4.0, 10, info={"recovery_attempts": 1}),
            TrialResult(3, "a", 3, 0, "failed", "timeout", 9.0, 10, safety_estops=1),
        ]
        m = deployment_metrics(rs)
        self.assertAlmostEqual(m["mtbf_trials"], 2.0)
        self.assertAlmostEqual(m["intervention_rate"], 0.25)
        self.assertAlmostEqual(m["estop_rate"], 0.25)
        self.assertAlmostEqual(m["duration_p50_s"], 3.0)
        self.assertAlmostEqual(m["recovery_rate"], 1.0)

    def test_human_judged_task(self) -> None:
        answers = iter(["", "", "i", "stuck"])
        task = HumanJudgedTask("pick the cube", early_stop=False, prompt=lambda _: next(answers))
        task.reset(None, np.random.default_rng(0), {"object": "cube"})  # type: ignore[arg-type]
        v = task.judge_after_timeout()
        self.assertEqual(v.status, SkillStatus.ABORTED)
        self.assertEqual(v.reason, "intervention:stuck")
        self.assertEqual(task.trial_info()["intervention_reason"], "stuck")


if __name__ == "__main__":
    unittest.main()
