"""应用层（`emb` 命令行）端到端测试：用标准格式数据和仓库内的配置调用各子命令。

- slam-eval：生成 TUM RGB-D 格式（`timestamp tx ty tz qx qy qz qw`）的真值与估计轨迹，
  已知扰动下 ATE / RPE / 尺度应与解析值一致；
- plan：用仓库内的技能目录与规则解析中文 / 英文指令；
- eval：纯 Python 运动学仿真的抓取放置（不需要 MuJoCo），专家见过位置全部成功；
  装了 MuJoCo 时再跑桌面物理场景的少量试验；
- data-check / replay：对 eval 录制的失败 episode 与生成的示教做质检和回放。
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


def run_cli(*argv: str) -> tuple[int, str]:
    from emb_apps.cli import main

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(list(argv))
    return code, buf.getvalue()


def _write_tum(path: Path, stamps: np.ndarray, xyz: np.ndarray, yaw: np.ndarray) -> None:
    lines = ["# timestamp tx ty tz qx qy qz qw"]
    for t, p, a in zip(stamps, xyz, yaw, strict=True):
        lines.append(
            f"{t:.6f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} 0 0 {math.sin(a / 2):.9f} {math.cos(a / 2):.9f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class SlamEvalCliTest(unittest.TestCase):
    """TUM 格式轨迹：圆周运动的底盘，估计轨迹 = 真值经刚体 / 相似变换 + 可选噪声。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        n = 200
        self.t = np.linspace(0.0, 20.0, n)
        th = self.t * 0.3
        self.xyz = np.stack([2.0 * np.cos(th), 2.0 * np.sin(th), np.full(n, 0.1)], axis=1)
        self.yaw = th + math.pi / 2
        _write_tum(self.dir / "gt.txt", self.t, self.xyz, self.yaw)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _est(self, scale: float = 1.0, noise_m: float = 0.0, dt: float = 0.0) -> Path:
        c, s = math.cos(0.7), math.sin(0.7)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        xyz = scale * (self.xyz @ R.T) + np.array([1.0, -2.0, 0.3])
        xyz += np.random.default_rng(0).normal(0.0, noise_m, size=xyz.shape) if noise_m else 0.0
        p = self.dir / "est.txt"
        _write_tum(p, self.t + dt, xyz, self.yaw + 0.7)
        return p

    def test_se3_alignment_recovers_exact(self) -> None:
        est = self._est()
        out = self.dir / "m.json"
        code, text = run_cli(
            "slam-eval", "--gt", str(self.dir / "gt.txt"), "--est", str(est), "--out", str(out)
        )
        self.assertEqual(code, 0)
        self.assertIn("ATE", text)
        d = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(d["matched"], 200)
        self.assertLess(d["ate_m"]["rmse"], 1e-6)
        self.assertLess(d["rpe_rot_deg"]["rmse"], 1e-4)

    def test_no_alignment_reports_offset(self) -> None:
        est = self._est()
        code, text = run_cli(
            "slam-eval",
            "--gt",
            str(self.dir / "gt.txt"),
            "--est",
            str(est),
            "--align",
            "none",
            "--json",
        )
        self.assertEqual(code, 0)
        self.assertGreater(json.loads(text)["ate_m"]["rmse"], 0.5)

    def test_sim3_recovers_scale(self) -> None:
        est = self._est(scale=1.7)
        code, text = run_cli(
            "slam-eval",
            "--gt",
            str(self.dir / "gt.txt"),
            "--est",
            str(est),
            "--align",
            "sim3",
            "--json",
        )
        self.assertEqual(code, 0)
        d = json.loads(text)
        self.assertAlmostEqual(d["scale"], 1.0 / 1.7, places=5)
        self.assertLess(d["ate_m"]["rmse"], 1e-6)

    def test_noise_level(self) -> None:
        est = self._est(noise_m=0.01)
        code, text = run_cli(
            "slam-eval", "--gt", str(self.dir / "gt.txt"), "--est", str(est), "--json"
        )
        self.assertEqual(code, 0)
        ate = json.loads(text)["ate_m"]["rmse"]
        self.assertGreater(ate, 0.012)  # 3 维各 1 cm → 约 1.7 cm
        self.assertLess(ate, 0.022)

    def test_time_offset(self) -> None:
        est = self._est(dt=0.5)
        code, text = run_cli(
            "slam-eval",
            "--gt",
            str(self.dir / "gt.txt"),
            "--est",
            str(est),
            "--offset",
            "-0.5",
            "--json",
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(text)["matched"], 200)


class PlanCliTest(unittest.TestCase):
    def test_plan_from_repo_rules(self) -> None:
        code, text = run_cli(
            "plan",
            "--catalog",
            str(CONFIGS / "task" / "skills.yaml"),
            "--rules",
            str(CONFIGS / "task" / "planner_rules.yaml"),
            "把杯子放到桌上",
        )
        self.assertEqual(code, 0)
        self.assertIn("校验通过", text)

    def test_info_lists_components(self) -> None:
        code, text = run_cli("info")
        self.assertEqual(code, 0)
        self.assertIn("scripted_pick_place", text)


class EvalCliTest(unittest.TestCase):
    """运动学仿真上的完整评测 → 报告 → 回归对比 → 失败录像回放。"""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _eval(self, experiment: str, out: Path, *extra: str) -> dict:  # type: ignore[type-arg]
        code, _ = run_cli(
            "eval", "-e", experiment, "--config-root", str(CONFIGS), "--out", str(out), *extra
        )
        self.assertEqual(code, 0)
        return json.loads((out / "report.json").read_text(encoding="utf-8"))

    def test_kinematic_expert_and_regression(self) -> None:
        base = self._eval(
            "sim_pick_place_expert", self.dir / "a", "task.protocol.trials_per_condition=3"
        )
        self.assertEqual(base["completed_trials"], base["planned_trials"])
        seen = {c["name"]: c for c in base["conditions"]}
        self.assertEqual(seen["seen_center"]["successes"], 3)
        # 同配置再跑一次：成功率不应判为回归。延迟按墙钟统计，机器繁忙时可能被判回归（退出码 3），
        # 这是预期行为，这里只检查成功率一项。
        code, _ = run_cli(
            "eval",
            "-e",
            "sim_pick_place_expert",
            "--config-root",
            str(CONFIGS),
            "--out",
            str(self.dir / "b"),
            "--baseline",
            str(self.dir / "a" / "report.json"),
            "task.protocol.trials_per_condition=3",
        )
        self.assertIn(code, (0, 3))
        md = (self.dir / "b" / "regression.md").read_text(encoding="utf-8")
        rows = [
            ln for ln in md.splitlines() if ln.startswith("| seen") or ln.startswith("| unseen")
        ]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(ln.rstrip().endswith("| 否 |") for ln in rows), md)

    @unittest.skipUnless(HAS_MUJOCO, "未安装 mujoco")
    def test_mujoco_tabletop_expert(self) -> None:
        rep = self._eval(
            "sim_pick_place_expert_mujoco", self.dir / "m", "task.protocol.trials_per_condition=2"
        )
        self.assertEqual(rep["overall"]["successes"], rep["overall"]["trials"])


if __name__ == "__main__":
    unittest.main()
