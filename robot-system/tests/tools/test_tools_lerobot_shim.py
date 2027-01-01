"""LeRobot 数据读取补丁（ADR-0028）与训练封装的测试。

- 版本保护、训练命令与 provenance：主环境就能跑；
- 补丁前后取值逐位相同：需要训练环境（lerobot），在临时目录里建一个 3 条 episode 的小数据集：
    /data/venvs/emb-train/bin/python -m pytest tests/tools/test_tools_lerobot_shim.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"tool_{name}", ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_shim_import_does_not_patch() -> None:
    """被 import 时不打补丁（只有作为脚本或 spawn worker 运行时才打）。"""
    shim = _tool("lerobot_train_shim")
    assert callable(shim.apply_patch)


def test_shim_version_guard() -> None:
    shim = _tool("lerobot_train_shim")
    shim.check_version(shim.TESTED_LEROBOT[0])
    with pytest.raises(RuntimeError, match="不在 lerobot_train_shim 测过的版本"):
        shim.check_version("9.9.9")
    shim.check_version("9.9.9", force=True)


def test_train_command_uses_shim_and_records_provenance(tmp_path: Path) -> None:
    tl = _tool("train_lerobot")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"split": {"train": ["a"]}}))
    out = tmp_path / "run"
    rc = tl.main(
        [
            "--policy",
            "act",
            "--dataset-repo-id",
            "local/x",
            "--dataset-root",
            str(tmp_path / "ds"),
            "--split",
            str(split),
            "--out",
            str(out),
            "--steps",
            "10",
            "--dry-run",
            "--",
            "--policy.device=cpu",
        ]
    )
    assert rc == 0
    prov = json.loads((out / "provenance.json").read_text())
    assert "lerobot_train_shim.py" in prov["command"]
    assert "--policy.push_to_hub=false" in prov["command"]
    assert f"--output_dir={out / 'train'}" in prov["command"]
    assert prov["command"].endswith("--policy.device=cpu")
    assert prov["split_sha256"] and prov["steps"] == 10
    assert {"torch", "lerobot", "numpy"} <= set(prov["versions"])
    assert set(prov["dataset"]) >= {"info_sha256", "stats_sha256", "emb_export_sha256"}


def _tiny_dataset(root: Path) -> object:
    lerobot_dataset = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
        "observation.images.cam": {
            "dtype": "image",
            "shape": (8, 8, 3),
            "names": ["height", "width", "channels"],
        },
    }
    ds = lerobot_dataset.LeRobotDataset.create(
        repo_id="local/shim_test", fps=30, features=features, root=root, use_videos=False
    )
    rng = np.random.default_rng(0)
    for ep in range(3):
        for _ in range(12 + ep):
            ds.add_frame(
                {
                    "observation.state": rng.normal(size=2).astype(np.float32),
                    "action": rng.normal(size=2).astype(np.float32),
                    "observation.images.cam": rng.integers(0, 256, (8, 8, 3), dtype=np.uint8),
                    "task": "t",
                }
            )
        ds.save_episode()
    ds.finalize()
    return lerobot_dataset.LeRobotDataset(
        "local/shim_test", root=root, delta_timestamps={"action": [i / 30 for i in range(10)]}
    )


def test_patch_returns_identical_values(tmp_path: Path) -> None:
    pytest.importorskip("lerobot")
    import torch
    from lerobot.datasets import dataset_reader as dr

    shim = _tool("lerobot_train_shim")
    ds = _tiny_dataset(tmp_path / "ds")
    idx = [0, 5, 11, 12, 20, len(ds) - 1]  # 含 episode 边界附近（未来动作需要填充）
    orig = dr.DatasetReader._query_hf_dataset
    ref = [ds[i] for i in idx]  # type: ignore[index]
    try:
        shim.apply_patch()
        assert dr.DatasetReader._query_hf_dataset is shim.patched_query_hf_dataset
        got = [ds[i] for i in idx]  # type: ignore[index]
    finally:
        dr.DatasetReader._query_hf_dataset = orig
    for a, b in zip(ref, got, strict=True):
        assert set(a) == set(b)
        for k in a:
            if isinstance(a[k], torch.Tensor):
                assert torch.equal(a[k], b[k]), k
            else:
                assert a[k] == b[k], k
