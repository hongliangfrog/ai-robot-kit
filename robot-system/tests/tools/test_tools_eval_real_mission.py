"""真机整机任务评测（ADR-0029）：判定交互、假完成统计、协议与遥操作配置可加载（脚本化操作员输入，不需要硬件）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "eval_real_mission", ROOT / "tools" / "eval_real_mission.py"
)
assert spec and spec.loader
erm = importlib.util.module_from_spec(spec)
sys.modules["eval_real_mission"] = erm
spec.loader.exec_module(erm)


def scripted(answers: list[str]):  # type: ignore[no-untyped-def]
    it = iter(answers)
    asked: list[str] = []

    def prompt(msg: str) -> str:
        asked.append(msg)
        return next(it)

    return prompt, asked


def test_judgement_retries_invalid_input_and_maps_reasons() -> None:
    prompt, _ = scripted(["x", "i", "bogus"])
    assert erm.ask_judgement(prompt) == ("intervention", "other")
    prompt, _ = scripted(["i", "stuck"])
    assert erm.ask_judgement(prompt) == ("intervention", "stuck")


def test_trials_interleave_conditions_and_count_false_completions() -> None:
    conds = [{"name": "seen", "setup": "a"}, {"name": "shifted", "setup": "b"}]
    claims = iter([(True, "ok"), (True, "ok"), (False, "grasp_missed"), (True, "ok")])

    def run_once(instr: str) -> tuple[bool, str]:
        assert instr == "把红色方块放到碗里"
        c = next(claims)
        if c[1] == "grasp_missed":
            raise RuntimeError("serial timeout")
        return c

    # 每次试验：开始确认、判定、备注
    prompt, asked = scripted(
        ["", "s", "", "", "f", "碗被碰歪", "", "f", "", "", "i", "collision_risk", ""]
    )
    rows = erm.run_trials(run_once, prompt, conds, 2, "把红色方块放到碗里")
    assert [r["condition"] for r in rows] == ["seen", "shifted", "seen", "shifted"]
    assert [r["judgement"] for r in rows] == ["success", "failure", "failure", "intervention"]
    assert [r["false_completion"] for r in rows] == [False, True, False, True]
    assert rows[2]["robot_reason"].startswith("RuntimeError")
    assert rows[3]["intervention_reason"] == "collision_risk"
    assert rows[1]["operator_note"] == "碗被碰歪"
    s = erm.summarize(rows, ["seen", "shifted"])
    assert s["overall"]["successes"] == 1 and s["overall"]["false_completions"] == 2
    assert s["overall"]["intervention_rate"] == 0.25
    assert s["conditions"]["shifted"]["interventions"] == 1
    md = erm.render(s, {"实验": "x"})
    assert "假完成 2 次" in md and "| seen | 1/2" in md
    assert "条件 seen：a" in asked[0]


def test_protocol_and_teleop_configs_load() -> None:
    sys.path.insert(0, str(ROOT / "packages" / "emb_core" / "src"))
    from emb_core.config import load_experiment, load_yaml

    proto = load_yaml(ROOT / "configs" / "eval" / "real_single_arm_v1.yaml")
    assert proto["instruction"] == "把红色方块放到碗里"
    assert [c["name"] for c in proto["conditions"]] == ["seen", "shifted"]
    cfg = load_experiment("single_arm_teleop", config_root=ROOT / "configs")
    assert cfg["policy"]["leader"]["require_zero_calibration"] is True
    assert list(cfg["robot"]["arms"]) == ["arm"]
    for name in (
        "single_arm_real",
        "single_arm_real_bringup",
        "single_arm_real_nav",
        "single_arm_real_full",
    ):
        c = load_experiment(name, config_root=ROOT / "configs")
        assert c["robot"]["hardware"] == "wheeled_single_arm" and c["sim"] is False


def test_uncalibrated_teleop_leader_refuses_to_build() -> None:
    pytest.importorskip("numpy")
    sys.path.insert(0, str(ROOT / "packages" / "emb_hal" / "src"))
    from emb_core.config import load_experiment
    from emb_core.errors import ConfigError
    from emb_hal.so101 import SO101Arm

    leader = dict(
        load_experiment("single_arm_teleop", config_root=ROOT / "configs")["policy"]["leader"]
    )
    leader.pop("type")
    with pytest.raises(ConfigError):
        SO101Arm(**leader)
