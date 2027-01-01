from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_apps.build import build_session
from emb_apps.cli import EXIT_OK, EXIT_REGRESSION, EXIT_USAGE, main
from emb_apps.selfcheck import run_self_check
from emb_core.config import load_experiment
from emb_core.errors import ConfigError
from emb_data import write_episode
from emb_data.schema import EpisodeMeta
from emb_mapping import Trajectory, write_tum

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"


def run_cli(*args: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        code = main(["--log-level", "ERROR", *args])
    return code, buf.getvalue()


class TestBuild(unittest.TestCase):
    def test_all_sim_experiments_build(self) -> None:
        for name in ("sim_reach_scripted", "sim_reach_ensemble", "sim_dual_reach"):
            cfg = load_experiment(name, config_root=CONFIGS)
            s = build_session(cfg, CONFIGS, with_policy=True, with_task="task" in cfg)
            self.assertEqual(set(s.safety), set(s.robot.arms))
            self.assertIsNotNone(s.policy)

    def test_real_robot_requires_calibration(self) -> None:
        cfg = load_experiment("so101_teleop", config_root=CONFIGS)
        with self.assertRaises(ConfigError):
            build_session(cfg, CONFIGS)

    def test_pass_through_forbidden_on_real_robot(self) -> None:
        cfg = load_experiment(
            "sim_reach_scripted",
            config_root=CONFIGS,
            overrides=["sim=false", "robot.safety.main=pass_through"],
        )
        with self.assertRaises(ConfigError):
            build_session(cfg, CONFIGS)

    def test_missing_safety_rejected(self) -> None:
        cfg = load_experiment(
            "sim_reach_scripted", config_root=CONFIGS, overrides=["robot.safety={}"]
        )
        with self.assertRaises(ConfigError):
            build_session(cfg, CONFIGS)

    def test_self_check_on_sim(self) -> None:
        cfg = load_experiment("sim_reach_scripted", config_root=CONFIGS)
        s = build_session(cfg, CONFIGS, with_policy=False)
        rep = run_self_check(s.robot, s.safety, samples=5, min_rate_hz=1.0, min_fps=1.0)
        self.assertTrue(rep.ok, rep.render())


class TestCli(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_info(self) -> None:
        code, out = run_cli("info")
        self.assertEqual(code, EXIT_OK)
        self.assertIn("policy:", out)

    def test_eval_and_regression(self) -> None:
        base_dir = self.out / "base"
        code, out = run_cli(
            "eval",
            "-e",
            "sim_reach_scripted",
            "--config-root",
            str(CONFIGS),
            "--out",
            str(base_dir),
            "task.protocol.trials_per_condition=3",
        )
        self.assertEqual(code, EXIT_OK, out)
        report = json.loads((base_dir / "report.json").read_text(encoding="utf-8"))
        rates = {c["name"]: c["rate"] for c in report["conditions"]}
        self.assertEqual(rates["near_center"], 1.0)
        self.assertEqual(rates["beyond_workspace"], 0.0)  # 安全链拦截
        self.assertIn("safety_estop", report["conditions"][2]["failure_reasons"])
        self.assertTrue((base_dir / "config.yaml").is_file())
        # 与自身对比：无回归
        code, _ = run_cli(
            "eval",
            "-e",
            "sim_reach_scripted",
            "--config-root",
            str(CONFIGS),
            "--out",
            str(self.out / "same"),
            "--baseline",
            str(base_dir / "report.json"),
            "task.protocol.trials_per_condition=3",
        )
        self.assertEqual(code, EXIT_OK)
        # 协议不同：不可比，按回归处理
        code, _ = run_cli(
            "eval",
            "-e",
            "sim_reach_scripted",
            "--config-root",
            str(CONFIGS),
            "--out",
            str(self.out / "diff"),
            "--baseline",
            str(base_dir / "report.json"),
            "task.protocol.trials_per_condition=2",
        )
        self.assertEqual(code, EXIT_REGRESSION)

    def test_config_error_exit_code(self) -> None:
        code, _ = run_cli("eval", "-e", "does_not_exist", "--config-root", str(CONFIGS))
        self.assertEqual(code, EXIT_USAGE)

    def test_slam_eval(self) -> None:
        t = np.linspace(0, 5, 50)
        poses = np.repeat(np.eye(4)[None], 50, axis=0)
        poses[:, 0, 3] = t
        gt = Trajectory(t, poses)
        est = gt.transformed(np.eye(4), scale=1.0)
        write_tum(self.out / "gt.txt", gt)
        write_tum(self.out / "est.txt", est)
        code, out = run_cli(
            "slam-eval",
            "--gt",
            str(self.out / "gt.txt"),
            "--est",
            str(self.out / "est.txt"),
            "--json",
        )
        self.assertEqual(code, EXIT_OK)
        self.assertLess(json.loads(out)["ate_m"]["rmse"], 1e-9)

    def test_data_check_and_split(self) -> None:
        root = self.out / "eps"
        from emb_data import Episode

        for i, obj in enumerate(["cup", "cup", "cube", "ball"]):
            t = np.arange(30) / 30.0
            q = np.stack([np.sin(t), np.cos(t)], axis=1)
            write_episode(
                root,
                Episode(
                    meta=EpisodeMeta(
                        episode_id=f"ep{i}",
                        task="pick",
                        robot="sim",
                        fps=30.0,
                        num_frames=30,
                        success=True,
                        object_id=obj,
                        position_id=f"p{i % 2}",
                        operator="t",
                    ),
                    timestamp_s=t,
                    states={"main": q},
                    action=q,
                    action_stamp_s=t,
                ),
            )
        code, out = run_cli(
            "data-check",
            "--root",
            str(root),
            "--split",
            "--unseen-objects",
            "ball",
            "--out",
            str(self.out / "dq.json"),
        )
        self.assertEqual(code, EXIT_OK, out)
        result = json.loads((self.out / "dq.json").read_text(encoding="utf-8"))
        self.assertEqual(result["split"]["test"], ["ep3"])

    def test_plan(self) -> None:
        code, out = run_cli(
            "plan",
            "--catalog",
            str(CONFIGS / "task" / "skills.yaml"),
            "--rules",
            str(CONFIGS / "task" / "planner_rules.yaml"),
            "把杯子放到水槽",
        )
        self.assertEqual(code, EXIT_OK)
        self.assertIn("pick", out)

    def test_outputs_dir_env(self) -> None:
        os.environ["EMB_OUTPUT_DIR"] = str(self.out / "outs")
        try:
            code, _out = run_cli(
                "eval",
                "-e",
                "sim_reach_scripted",
                "--config-root",
                str(CONFIGS),
                "task.protocol.trials_per_condition=1",
            )
        finally:
            os.environ.pop("EMB_OUTPUT_DIR")
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(len(list((self.out / "outs").rglob("report.json"))), 1)


if __name__ == "__main__":
    unittest.main()
