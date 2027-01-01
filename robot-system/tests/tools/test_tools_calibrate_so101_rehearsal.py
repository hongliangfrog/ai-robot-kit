"""标定向导完整演练（ADR-0029）：假从臂 + 脚本化"操作员"，在配置副本上依次跑 zero → limits → effort → check。

假手臂有一组"真实"的符号 / 偏置（模拟舵机装配方向与 LeRobot 中位），操作员按提示摆零位、逐个关节朝正方向转、
推满行程。演练结束后：写回的符号 / 偏置等于真实值，限位落在硬件描述内，安全链能加载，check 通过。
"""

from __future__ import annotations

import builtins
import importlib.util
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "calibrate_so101", ROOT / "tools" / "calibrate_so101.py"
)
assert spec and spec.loader
cal_tool = importlib.util.module_from_spec(spec)
sys.modules["calibrate_so101"] = cal_tool
spec.loader.exec_module(cal_tool)

from emb_hal.fakes import FakeSOFollower

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TRUE_SIGN = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
TRUE_OFF = np.array([0.3, -0.5, 0.2, 0.1, -0.4])


def reading_deg(q: np.ndarray) -> np.ndarray:
    """真实手臂：URDF 角 q → LeRobot 读数（度）。"""
    return np.degrees((q - TRUE_OFF) * TRUE_SIGN)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for sub in ("robot", "safety", "hardware"):
        (tmp_path / sub).mkdir()
    text = (ROOT / "configs" / "robot" / "wheeled_single_arm_real.yaml").read_text(encoding="utf-8")
    (tmp_path / "robot" / "rehearsal.yaml").write_text(
        text.replace("type: so101\n", "type: fake_so101\n"), encoding="utf-8"
    )
    shutil.copy(ROOT / "configs" / "safety" / "so101_single_arm.json", tmp_path / "safety")
    shutil.copy(ROOT / "configs" / "hardware" / "wheeled_single_arm.yaml", tmp_path / "hardware")
    yield tmp_path
    cal_tool._set_root(ROOT / "configs")


def _dev() -> FakeSOFollower:
    return FakeSOFollower.instances[-1]


def _set(q: np.ndarray, gripper: float = 50.0) -> None:
    v = reading_deg(q)
    d = _dev()
    for j, x in zip(JOINTS, v, strict=True):
        d.pos[f"{j}.pos"] = float(x)
    d.pos["gripper.pos"] = gripper


def test_full_rehearsal(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = ["--robot", "rehearsal", "--config-root", str(root)]

    # 1) zero：操作员按提示摆姿态
    def operator(msg: str) -> str:
        if "零位姿态" in msg or "转回零位" in msg:
            _set(np.zeros(5))
        else:
            i = next(k for k, j in enumerate(JOINTS) if f"只把 {j}" in msg)
            q = np.zeros(5)
            q[i] = np.radians(25.0)
            _set(q)
        return ""

    monkeypatch.setattr(builtins, "input", operator)
    assert cal_tool.main(["zero", *args, "--write"]) == 0
    arm = yaml.safe_load((root / "robot" / "rehearsal.yaml").read_text(encoding="utf-8"))["arms"][
        "arm"
    ]
    np.testing.assert_array_equal(arm["joint_signs"][:5], TRUE_SIGN)
    np.testing.assert_allclose(arm["joint_offsets_rad"][:5], TRUE_OFF, atol=1e-4)
    assert "# tools/calibrate_so101.py zero 写入" in (root / "robot" / "rehearsal.yaml").read_text(
        encoding="utf-8"
    )
    assert not _dev().bus.torque  # 标定期间舵机卸力

    # 2) limits：1.6 s 内操作员把每个关节推到 ±1.2 rad、夹爪全开全闭
    stop = threading.Event()

    def sweep() -> None:
        k = 0
        while not stop.is_set():
            q = np.zeros(5)
            q[k % 5] = 1.2 if (k // 5) % 2 == 0 else -1.2
            _set(q, gripper=100.0 if k % 2 else 0.0)
            k += 1
            time.sleep(0.06)

    monkeypatch.setattr(builtins, "input", lambda msg: "")
    t = threading.Thread(target=sweep, daemon=True)
    t.start()
    try:
        assert cal_tool.main(["limits", *args, "--seconds", "1.6", "--write"]) == 0
    finally:
        stop.set()
        t.join()
    arm = yaml.safe_load((root / "robot" / "rehearsal.yaml").read_text(encoding="utf-8"))["arms"][
        "arm"
    ]
    np.testing.assert_allclose(arm["lower_rad"][:5], [-1.15] * 5, atol=1e-3)
    np.testing.assert_allclose(arm["upper_rad"][:5], [1.15] * 5, atol=1e-3)
    sdoc = json.loads((root / "safety" / "so101_single_arm.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(sdoc["joint_limits"]["lower_rad"][:5], [-1.10] * 5, atol=1e-3)

    # 3) effort + 4) check
    assert cal_tool.main(["effort", *args, "--servo", "12v", "--write"]) == 0
    assert cal_tool.main(["check", *args, "--no-files"]) == 0
    from emb_safety.config import load_chain

    load_chain(root / "safety" / "so101_single_arm.json", 1 / 30, ROOT / "configs")
    assert sorted(p.name for p in (root / "calib" / "_work").glob("*.json")) == [
        "so101_arm_effort.json",
        "so101_arm_limits.json",
        "so101_arm_zero.json",
    ]

    # 5) read：摆回零位读到 0
    _set(np.zeros(5))

    def hold_zero(msg: str) -> str:
        return ""

    monkeypatch.setattr(builtins, "input", hold_zero)
    assert cal_tool.main(["read", *args]) == 0


def test_limits_refuses_before_zero(root: Path) -> None:
    assert (
        cal_tool.main(
            ["limits", "--robot", "rehearsal", "--config-root", str(root), "--seconds", "0.1"]
        )
        == 1
    )
