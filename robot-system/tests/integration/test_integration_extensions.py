"""跨包集成测试：验证方案 8.0.11 的扩展场景"只改配置、不改调用方"。

全部在仿真中运行（SimClock，CPU，数秒内完成），CI 每次 push 执行。
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import yaml

from emb_apps.build import build_session
from emb_core.config import load_experiment
from emb_core.geometry import Transform
from emb_core.interfaces import Detection, SkillStatus
from emb_eval import EvalRunner, summarize
from emb_inference import PolicyServer
from emb_mapping import ObjectMap, OdometryLocalizer, detection_to_map
from emb_skills import BaseMoveSkill, ControlLoop, JointMoveSkill, PolicySkill
from emb_task import RuleBasedPlanner, SkillCatalog, TaskExecutor

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def session(name: str, *overrides: str, task: bool = True):  # type: ignore[no-untyped-def]
    cfg = load_experiment(name, config_root=CONFIGS, overrides=list(overrides))
    return build_session(cfg, CONFIGS, with_policy=True, with_task=task)


def run_eval(s):  # type: ignore[no-untyped-def]
    s.robot.connect()
    try:
        run = EvalRunner(
            s.robot, s.policy, s.safety, s.task, s.clock, s.loop, s.protocol, auto_reset_safety=True
        ).run()
    finally:
        s.robot.disconnect()
    return summarize(run.results, s.name, s.protocol.fingerprint(), run.planned_trials)


class TestLocalVsRemotePolicy(unittest.TestCase):
    """换策略部署方式（本地 → 远程推理服务）：评测结果应完全一致。"""

    def test_remote_policy_same_results(self) -> None:
        overrides = ("task.protocol.trials_per_condition=2",)
        local = run_eval(session("sim_reach_scripted", *overrides))
        serving = session("sim_reach_scripted", task=False)
        with PolicyServer(serving.policy, port=0) as server:
            _, port = server.address
            remote = run_eval(
                session("sim_reach_scripted", *overrides, f"policy={{type: remote, port: {port}}}")
            )
        self.assertEqual(
            [c.success.successes for c in local.conditions],
            [c.success.successes for c in remote.conditions],
        )
        self.assertEqual(local.protocol_fingerprint, remote.protocol_fingerprint)


class TestExecutorModes(unittest.TestCase):
    def test_ensemble_config_runs(self) -> None:
        report = run_eval(session("sim_reach_ensemble", "task.protocol.trials_per_condition=2"))
        c = report.condition("near_center")
        assert c is not None
        self.assertEqual(c.success.successes, 2)


class TestDualArm(unittest.TestCase):
    """单臂 → 双臂：只换机器人配置，控制循环、安全链、策略代码不变。"""

    def test_dual_arm_loop(self) -> None:
        s = session("sim_dual_reach", task=False)
        self.assertEqual(set(s.safety), {"left", "right"})
        s.robot.connect()
        result = ControlLoop(s.robot, s.policy, s.safety, s.clock, s.loop).run()
        s.robot.disconnect()
        self.assertEqual(result.reason, "timeout")
        self.assertEqual(result.safety_estops, 0)


class TestMobileManipulationTask(unittest.TestCase):
    """底盘 + 单臂：规则规划 → 计划校验 → 技能执行 → 语义地图定位目标。"""

    def test_long_horizon_pipeline(self) -> None:
        # 加底盘：只把机器人配置换成 sim_mobile_arm3，其余配置不变（方案 8.0.11）
        base_cfg = load_experiment("sim_reach_scripted", config_root=CONFIGS)
        base_cfg["robot"] = yaml.safe_load(
            (CONFIGS / "robot" / "sim_mobile_arm3.yaml").read_text(encoding="utf-8")
        )
        s = build_session(base_cfg, CONFIGS, with_policy=True, with_task=False)
        s.robot.connect()
        assert s.robot.base is not None

        # 语义地图：相机看到杯子，定位到地图坐标
        localizer = OdometryLocalizer(s.robot.base, is_ground_truth=True)
        smap = ObjectMap()
        frame = s.robot.cameras["head"].read()
        T_map_body = Transform.from_matrix(localizer.latest().T_map_body)  # type: ignore[union-attr]
        T_body_cam = Transform.from_xyz_rpy(
            [0.0, 0.0, 0.5], [-np.pi / 2, 0.0, -np.pi / 2]
        )  # 光学坐标系：z 朝前
        p = detection_to_map(
            Detection("cup", 0.9, (28, 20, 36, 28)), frame, T_map_body @ T_body_cam
        )
        assert p is not None
        smap.observe("cup", p, frame.stamp_s, 0.9)
        cup = smap.query("cup")[0]
        self.assertAlmostEqual(float(cup.position_m[0]), 1.0, delta=0.05)  # 前方 1 m（合成深度）

        # 技能：导航（底盘到杯子前 0.5 m）/ 抓取 / 放置（关节到达）
        move = BaseMoveSkill(s.robot, s.clock, timeout_s=30.0)
        joint = JointMoveSkill(s.robot, s.safety, s.clock, s.loop)
        targets = {"table": float(cup.position_m[0]) - 0.5, "sink": 0.0}

        class Navigate:
            name = "navigate_to"

            def execute(self, args):  # type: ignore[no-untyped-def]
                pose = s.robot.base.read_state().pose  # type: ignore[union-attr]
                return move.execute({"dx_m": targets.get(args["target"], 0.0) - pose.x_m})

        class Reach:
            def __init__(self, name: str, q: list[float]) -> None:
                self.name = name
                self.q = q

            def execute(self, args):  # type: ignore[no-untyped-def]
                return joint.execute({"q_rad": self.q})

        skills = {
            "navigate_to": Navigate(),
            "pick": Reach("pick", [0.0, 0.6, -0.8]),
            "place": Reach("place", [0.8, 0.3, -0.4]),
            "go_home": Reach("go_home", [0.0, 0.0, 0.0]),
        }
        rules = yaml.safe_load(
            (CONFIGS / "task" / "planner_rules.yaml").read_text(encoding="utf-8")
        )
        executor = TaskExecutor(
            skills,  # type: ignore[arg-type]
            SkillCatalog.load(CONFIGS / "task" / "skills.yaml"),
            RuleBasedPlanner(rules["rules"], rules["aliases"]),
            max_retries=1,
        )
        result = executor.run("把杯子放到水槽")
        s.robot.disconnect()
        self.assertTrue(result.success, result.reason)
        self.assertEqual(
            [st.skill for st in result.steps], ["navigate_to", "pick", "navigate_to", "place"]
        )
        self.assertTrue(all(st.result.status is SkillStatus.SUCCEEDED for st in result.steps))


class TestPolicySkillWithEval(unittest.TestCase):
    def test_policy_skill_reuses_session(self) -> None:
        s = session("sim_reach_scripted", task=False)
        s.robot.connect()
        goal = np.array([0.4, 0.2, -0.3])
        skill = PolicySkill(
            "reach",
            s.robot,
            s.policy,
            s.safety,
            s.clock,
            s.loop,
            success=lambda obs: bool(np.max(np.abs(obs.joint().position_rad - goal)) < 0.03),
            features=lambda args: {"goal_q_rad": goal},
        )
        self.assertTrue(skill.execute({}).ok)
        s.robot.disconnect()


if __name__ == "__main__":
    unittest.main()
