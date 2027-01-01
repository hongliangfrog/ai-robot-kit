"""轮式单臂上真机前的准备（ADR-0029）：无硬件干跑、标定门禁、配置一致性。

- 干跑：`tools/bringup.py --experiment single_arm_dryrun --dry-run` L0 ~ L3 全部通过（真实驱动 + 假传输层）；
- 门禁：提交的真机配置未标定时 `calibrate_so101.py check` 退出码 1，`--dry-run` 拒绝真实设备；
- 一致性：单臂硬件描述 ↔ MJCF ↔ URDF、真机 / 干跑 / 仿真三份机器人配置只差设备与标定值。
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def _run(
    args: list[str], env: dict[str, str] | None = None, timeout: int = 300
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PY, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, **(env or {})},
    )


def test_dry_run_bringup_levels_0_to_3_pass() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for level in range(4):
            r = _run(
                [
                    "tools/bringup.py",
                    "--experiment",
                    "single_arm_dryrun",
                    "--level",
                    str(level),
                    "--dry-run",
                ],
                env={"EMB_DATA_DIR": tmp},
            )
            assert r.returncode == 0, f"L{level}\n{r.stdout[-3000:]}\n{r.stderr[-2000:]}"
            assert f"== L{level} 通过" in r.stdout
        assert sorted(p.name[-7:] for p in (Path(tmp) / "bringup" / "dryrun").glob("*.json")) == [
            "L0.json",
            "L1.json",
            "L2.json",
            "L3.json",
        ]
        assert not list((Path(tmp) / "bringup").glob("*.json"))  # 干跑不产生真机通过记录


def test_dry_run_refuses_real_devices() -> None:
    r = _run(
        ["tools/bringup.py", "--experiment", "single_arm_real_bringup", "--level", "0", "--dry-run"]
    )
    assert r.returncode == 2 and "只允许假设备" in r.stderr


def test_committed_real_config_fails_calibration_gate() -> None:
    r = _run(
        ["tools/calibrate_so101.py", "check", "--robot", "wheeled_single_arm_real", "--no-files"]
    )
    assert r.returncode == 1
    assert "不允许上电运动" in r.stdout


def test_real_dryrun_sim_configs_differ_only_in_devices_and_calibration() -> None:
    load = lambda n: yaml.safe_load(
        (ROOT / "configs" / "robot" / f"{n}.yaml").read_text(encoding="utf-8")
    )
    real, dry, sim = (
        load("wheeled_single_arm_real"),
        load("wheeled_single_arm_dryrun"),
        load("wheeled_single_arm"),
    )
    assert list(real["arms"]) == list(dry["arms"]) == list(sim["arms"]) == ["arm"]
    assert real["hardware"] == dry["hardware"] == sim["hardware"] == "wheeled_single_arm"
    calib = {"type", "lower_rad", "upper_rad", "joint_signs", "joint_offsets_rad", "load_to_nm"}
    ra, da = real["arms"]["arm"], dry["arms"]["arm"]
    assert {k: v for k, v in ra.items() if k not in calib} == {
        k: v for k, v in da.items() if k not in calib
    }
    for sec in ("base", "lidar", "cameras"):
        strip = lambda d: {k: v for k, v in d.items() if k not in ("type", "map", "start_pose")}
        if sec == "cameras":
            assert strip(real[sec]["head"]) == strip(dry[sec]["head"])
        else:
            assert strip(real[sec]) == strip(dry[sec])
    for k in calib - {"type"}:  # 干跑的标定值全部填了（真机的全部为空）
        assert da[k] is not None and "None" not in str(da[k]), k
        assert ra[k] is None or None in ra[k], k
    # 真机底盘运动学与硬件描述一致（omni3 ↔ holonomic）
    hw = yaml.safe_load(
        (ROOT / "configs" / "hardware" / "wheeled_single_arm.yaml").read_text(encoding="utf-8")
    )
    assert real["base"]["holonomic"] == (hw["base"]["kind"] == "omni3")


def test_single_arm_models_agree_with_hardware_spec() -> None:
    mujoco = pytest.importorskip("mujoco")
    sys.path.insert(0, str(ROOT / "packages" / "emb_core" / "src"))
    from emb_core.hardware import HardwareSpec
    from emb_core.urdf import UrdfModel

    spec = HardwareSpec.load(ROOT / "configs" / "hardware" / "wheeled_single_arm.yaml")
    assert spec.arm_sides == ("arm",)
    m = mujoco.MjModel.from_xml_path(
        str(ROOT / "assets" / "robots" / "wheeled_single_arm" / "wheeled_single_arm.xml")
    )
    assert m.nu == 3 + 6
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(d.body("arm_base").xpos, spec.arm_mount("arm"), atol=1e-9)
    for j in spec.arm_joints:
        np.testing.assert_allclose(m.joint(f"arm_{j.name}").range, [j.lower, j.upper], atol=1e-6)
    urdf = UrdfModel.from_file(
        ROOT / "assets" / "robots" / "wheeled_single_arm" / "wheeled_single_arm.urdf"
    )
    np.testing.assert_allclose(
        urdf.fixed_transform("base_link", "arm_base").translation_m,
        spec.arm_mount("arm"),
        atol=1e-9,
    )
    # 生成物最新
    r = _run(
        ["tools/hw_gen.py", "all", "--check", "--spec", "configs/hardware/wheeled_single_arm.yaml"]
    )
    assert r.returncode == 0, r.stdout + r.stderr
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "r.xml"
        assert (
            _run(
                ["tools/build_wheeled_humanoid.py", "--variant", "single_arm", "--out", str(out)]
            ).returncode
            == 0
        )
        committed = ROOT / "assets" / "robots" / "wheeled_single_arm" / "wheeled_single_arm.xml"
        assert out.read_text(encoding="utf-8") == committed.read_text(encoding="utf-8")


def test_so101_chain_is_exact_conversion_of_official_urdf() -> None:
    r = _run(["tools/so101_chain_from_urdf.py", "--check"])
    assert r.returncode == 0, r.stdout + r.stderr


def test_teleop_record_qc_and_export_dry_run() -> None:
    """示教链路干跑：假主臂 → 安全链 → 假从臂 → 录制 → 质检（真机阈值）→（训练环境）导出 LeRobot。"""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "eps"
        for i in range(2):
            r = _run(
                [
                    "-m",
                    "emb_apps.cli",
                    "record",
                    "--experiment",
                    "single_arm_teleop_dryrun",
                    "--yes",
                    "--out",
                    str(out),
                    "--task",
                    "把红色方块放到碗里",
                    "--object-id",
                    "cube",
                    "--position-id",
                    f"p{i}",
                    "--prefix",
                    f"ep{i}_",
                ]
            )
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        eps = sorted(out.iterdir())
        assert len(eps) == 2
        z = np.load(eps[0] / "data.npz")
        assert (
            z["action"].shape[1] == 6 and float(np.ptp(z["state/arm"][:, 0])) > 0.3
        )  # 从臂确实跟着主臂动了
        split = Path(tmp) / "split.json"
        # 真机阈值，只把丢帧放宽：开发机满载（评测 + 测试同时跑）时假设备的 30 Hz 节拍会丢 1 ~ 2 帧，与链路无关
        th = Path(tmp) / "th.yaml"
        th.write_text(
            (ROOT / "configs" / "data" / "quality_real.yaml")
            .read_text(encoding="utf-8")
            .replace("max_drop_rate: 0.01", "max_drop_rate: 0.10"),
            encoding="utf-8",
        )
        r = _run(
            [
                "-m",
                "emb_apps.cli",
                "data-check",
                "--root",
                str(out),
                "--thresholds",
                str(th),
                "--split",
                "--val-fraction",
                "0",
                "--out",
                str(split),
            ]
        )
        assert "未通过 0 条" in r.stdout, r.stdout[-2000:]
        r = _run(["-m", "emb_apps.cli", "data-check", "--root", str(out)])
        assert (
            "camera_lag" in r.stdout or "未通过 2 条" in r.stdout
        )  # 默认（仿真）阈值对真机节拍过严
        if importlib.util.find_spec("lerobot") is not None:
            r = _run(
                [
                    "tools/export_lerobot.py",
                    "--episodes",
                    str(out),
                    "--split",
                    str(split),
                    "--subset",
                    "train",
                    "--repo-id",
                    "local/t",
                    "--out",
                    str(Path(tmp) / "lr"),
                ],
                timeout=600,
            )
            assert r.returncode == 0 and "导出 2 条" in r.stdout, (
                r.stdout[-2000:] + r.stderr[-2000:]
            )


def test_dry_run_level4_relocalize_and_navigate_on_living_room_map() -> None:
    """L4 干跑：真机导航配置（限速、碰撞监控、guarded 定位）+ 客餐厅地图，假激光按地图光线求交（约 90 s）。"""
    with tempfile.TemporaryDirectory() as tmp:
        r = _run(
            [
                "tools/bringup.py",
                "--experiment",
                "single_arm_dryrun_nav",
                "--level",
                "4",
                "--dry-run",
                "--force",
                "--target",
                "table",
            ],
            env={"EMB_DATA_DIR": tmp},
            timeout=600,
        )
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
        assert "[通过] 激光重定位" in r.stdout and "[通过] 导航到 table" in r.stdout


def test_dryrun_maps_are_current() -> None:
    pytest.importorskip("mujoco")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "m.yaml"
        r = _run(["tools/make_dryrun_map.py", "--out", str(out)], env={"MUJOCO_GL": "egl"})
        assert r.returncode == 0, r.stderr[-2000:]
        for suffix in ("", "_lidar"):
            new = (Path(tmp) / f"m{suffix}.pgm").read_bytes()
            old = (ROOT / "configs" / "maps" / f"dryrun_living_room{suffix}.pgm").read_bytes()
            assert new == old, suffix
