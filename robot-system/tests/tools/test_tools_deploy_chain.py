"""学习策略部署链路的工具测试（收敛计划第 2 步）。

主环境（没有 torch / lerobot / onnxruntime）里能跑的：划分选择、汇总、部署矩阵的记录与计时、评测套件引用的配置存在。
需要训练环境的（onnxruntime / onnx / safetensors）用 importorskip，在主环境里自动跳过：
    /data/venvs/emb-train/bin/python -m pytest tests/tools/test_tools_deploy_chain.py
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "packages" / "emb_runtime" / "tests" / "data"


def _tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"tool_{name}", ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- export_lerobot：要导出哪些 episode


class TestSelectEpisodes:
    sel = staticmethod(_tool("export_lerobot").select_episode_ids)

    def test_split_subset_keeps_split_order(self) -> None:
        split = {"split": {"train": ["e3", "e1"], "val": ["e2"]}}
        ids, skipped = self.sel(["e1", "e2", "e3"], split, "train", None)
        assert ids == ["e3", "e1"] and skipped == []

    def test_no_split_exports_all_sorted(self) -> None:
        ids, _ = self.sel(["b", "a"], None, "train", None)
        assert ids == ["a", "b"]

    def test_failures_skipped_before_limit(self) -> None:
        ok = {"e1": False, "e2": True, "e3": True}
        ids, skipped = self.sel(["e1", "e2", "e3"], None, "train", ok.__getitem__, limit=1)
        assert ids == ["e2"] and skipped == ["e1"]

    def test_missing_episode_is_error(self) -> None:
        with pytest.raises(KeyError):
            self.sel(["e1"], {"split": {"train": ["e1", "e9"]}}, "train", None)

    def test_test_ids_never_leak_into_train(self) -> None:
        split = {"split": {"train": ["a", "b"], "test": ["c"]}}
        ids, _ = self.sel(["a", "b", "c"], split, "train", None)
        assert "c" not in ids


# ---------------------------------------------------------------- summarize_act_eval：汇总口径


def _report(path: Path, name: str, k: int, n: int, fails: dict[str, int]) -> None:
    path.mkdir(parents=True)
    rep = {
        "conditions": [
            {
                "name": name,
                "successes": k,
                "trials": n,
                "rate": k / n,
                "ci95_low": 0.1,
                "ci95_high": 0.9,
                "failure_reasons": fails,
                "mean_duration_s": 7.5,
            }
        ],
        "latency_ms": {"count": 10, "mean_ms": 20.0, "p50_ms": 18.0, "p99_ms": 30.0},
        "metadata": {"git_commit": "abc", "config_hash": "def"},
    }
    (path / "report.json").write_text(json.dumps(rep))


def test_summarize_reads_reports_and_orders_known_first(tmp_path: Path, capsys: Any) -> None:
    mod = _tool("summarize_act_eval")
    _report(tmp_path / "zz_custom", "train_region", 1, 2, {"timeout": 1})
    _report(tmp_path / "act", "train_region", 41, 50, {"timeout": 9})
    (tmp_path / "broken").mkdir()  # 没有 report.json 的目录跳过
    out_json = tmp_path / "s.json"
    assert mod.main(["--root", str(tmp_path), "--json", str(out_json)]) == 0
    table = capsys.readouterr().out
    assert table.index("| act |") < table.index("| zz_custom |")
    assert "82.0%" in table and "timeout 9" in table and "18.0 / 30.0" in table
    data = json.loads(out_json.read_text())
    assert set(data) == {"act", "zz_custom"}
    assert data["act"]["conditions"]["train_region"]["successes"] == 41
    assert data["act"]["commit"] == "abc"


# ---------------------------------------------------------------- deploy_matrix：结果记录与计时


def test_deploy_matrix_update_merges_sections(tmp_path: Path) -> None:
    mod = _tool("deploy_matrix")
    f = tmp_path / "m.json"
    mod._update(f, "quantize", {"a": 1})
    mod._update(f, "bench", {"rows": []})
    mod._update(f, "quantize", {"a": 2})  # 同名段覆盖，其他段保留
    assert json.loads(f.read_text()) == {"quantize": {"a": 2}, "bench": {"rows": []}}


def test_deploy_matrix_bench_one_counts_and_orders_percentiles() -> None:
    mod = _tool("deploy_matrix")

    class FakeRt:
        calls = 0

        def infer(self, _s: Any, _ims: Any) -> None:
            FakeRt.calls += 1

    rt = FakeRt()
    r = mod._bench_one(rt, [(None, [])], warmup=3, iters=20)
    assert FakeRt.calls == 23 and r["iters"] == 20
    assert 0 <= r["p50_ms"] <= r["p99_ms"]


def test_deploy_matrix_variant_files_are_unique() -> None:
    mod = _tool("deploy_matrix")
    assert len(set(mod.VARIANTS.values())) == len(mod.VARIANTS)
    assert set(mod.MIXED) <= set(mod.VARIANTS)


# ---------------------------------------------------------------- 评测套件脚本


def test_eval_scripts_parse_and_reference_existing_experiments() -> None:
    for sh in (
        "run_act_eval.sh",
        "run_act_data_ablation.sh",
        "run_act_data.sh",
        "build_runtime_ort.sh",
    ):
        subprocess.run(["bash", "-n", str(ROOT / "tools" / sh)], check=True)
    text = (ROOT / "tools" / "run_act_eval.sh").read_text()
    text += (ROOT / "tools" / "run_act_data_ablation.sh").read_text()
    exps = set(re.findall(r"\b(living_room_[a-z0-9_]+)\b", text)) - {"living_room_v2"}
    exps = {e for e in exps if not e.startswith("living_room_v2_")}
    assert exps, "没有找到实验名"
    for e in exps:
        assert (ROOT / "configs" / "experiment" / f"{e}.yaml").is_file(), e


def test_summarize_order_covers_eval_suite_names() -> None:
    """run_act_eval.sh 产出的每个结果名都在汇总的 ORDER 里（报告表格的行顺序固定）。"""
    order = set(_tool("summarize_act_eval").ORDER)
    names = set(
        re.findall(r"^\s*run ([a-z0-9_]+) ", (ROOT / "tools" / "run_act_eval.sh").read_text(), re.M)
    )
    names |= {
        f"cpp_{v}"
        for v in re.findall(
            r"for v in ([a-z0-9_ ]+); do", (ROOT / "tools" / "run_act_eval.sh").read_text()
        )[0].split()
    }
    assert names - {'"cpp_$v"'} <= order, names - order


# ---------------------------------------------------------------- 需要训练环境：ONNX Runtime 前后处理与量化


def _tiny() -> Any:
    pytest.importorskip("onnxruntime")
    from emb_policies.ort_runtime import OrtPolicyRuntime

    return OrtPolicyRuntime(
        str(DATA / "tiny_policy.onnx"), str(DATA / "tiny_policy.normalizer.json")
    )


def _expected_tiny(s: np.ndarray, m: float) -> np.ndarray:
    """tiny_policy 的解析解（与 C++ BackendConformance.PolicyRuntimeImageAndChunk 同一组公式）。"""
    w, b = 0.5, np.array([0.1, 0.2, 0.3])
    y = np.concatenate([w * (s[:3] + s[3:]) + b + (k + 1) * m for k in range(2)])
    return y * 2.0 + 0.5  # action std 2、mean 0.5


def test_ort_runtime_matches_closed_form_with_resize() -> None:
    rt = _tiny()
    assert rt.image_names == ["cam"] and rt.state_dim == 6 and rt.output_dim == 6
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    img = np.full((8, 8, 3), 153, np.uint8)  # 缩放到 4×4 后仍为 153：(153/255 - 0.5)/0.25 = 0.4
    np.testing.assert_allclose(rt.infer(s, [img]), _expected_tiny(s, 0.4), atol=1e-5)


def test_ort_runtime_feeds_are_normalized_float32() -> None:
    rt = _tiny()
    f = rt.feeds(np.zeros(6), [np.zeros((4, 4, 3), np.uint8)])
    assert f["observation.state"].shape == (1, 6) and f["observation.state"].dtype == np.float32
    assert f["observation.images.cam"].shape == (1, 3, 4, 4)
    np.testing.assert_allclose(f["observation.images.cam"], -2.0)  # (0 - 0.5) / 0.25


def test_ort_runtime_rejects_wrong_inputs() -> None:
    from emb_core.errors import ValidationError

    rt = _tiny()
    with pytest.raises(ValidationError):
        rt.infer(np.zeros(5), [np.zeros((4, 4, 3), np.uint8)])
    with pytest.raises(ValidationError):
        rt.infer(np.zeros(6), [])


def test_ort_runtime_requires_camera_params(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from emb_core.errors import ConfigError
    from emb_policies.ort_runtime import OrtPolicyRuntime

    norm = json.loads((DATA / "tiny_policy.normalizer.json").read_text())
    norm["images"] = {}
    p = tmp_path / "n.json"
    p.write_text(json.dumps(norm))
    with pytest.raises(ConfigError):
        OrtPolicyRuntime(str(DATA / "tiny_policy.onnx"), str(p))


def test_runtime_policy_python_impl_wraps_ort_runtime() -> None:
    pytest.importorskip("onnxruntime")
    from emb_core.types import CameraFrame, JointState, Observation
    from emb_policies.runtime_policy import RuntimePolicy

    pol = RuntimePolicy(
        str(DATA / "tiny_policy.onnx"),
        "onnx",
        ("main/a", "main/b", "main/c"),
        normalizer_path=str(DATA / "tiny_policy.normalizer.json"),
        horizon=2,
        impl="python",
    )
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    obs = Observation(
        stamp_s=1.0,
        joints={"main": JointState(names=tuple("abcdef"), position_rad=s, stamp_s=1.0)},
        images={"cam": CameraFrame(color=np.full((8, 8, 3), 153, np.uint8), stamp_s=1.0)},
    )
    chunk = pol.act(obs)
    assert chunk.positions_rad.shape == (2, 3)
    np.testing.assert_allclose(chunk.positions_rad.reshape(-1), _expected_tiny(s, 0.4), atol=1e-5)


def test_export_onnx_normalizer_matches_runtime_preprocessing(tmp_path: Path) -> None:
    """export_onnx 的前处理（一致性检查用）与 OrtPolicyRuntime.feeds（部署用）逐项一致。"""
    pytest.importorskip("onnxruntime")
    st = pytest.importorskip("safetensors.numpy")
    from emb_policies.ort_runtime import OrtPolicyRuntime

    mod = _tool("export_onnx")
    rng = np.random.default_rng(0)
    pre = {
        "observation.state.mean": rng.normal(size=6).astype(np.float32),
        "observation.state.std": rng.uniform(0.5, 2, 6).astype(np.float32),
        "observation.images.cam.mean": np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1),
        "observation.images.cam.std": np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1),
    }
    post = {
        "action.mean": rng.normal(size=3).astype(np.float32),
        "action.std": rng.uniform(0.5, 2, 3).astype(np.float32),
    }
    st.save_file(pre, str(tmp_path / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
    st.save_file(
        post, str(tmp_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
    )
    (tmp_path / "policy_preprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": "normalizer_processor", "config": {"eps": 1e-6}}]})
    )
    norm = mod.build_normalizer(tmp_path, ["cam"], (4, 4))
    assert norm["state"]["eps"] == 1e-6 and norm["images"]["cam"]["out_h"] == 4
    np.testing.assert_allclose(norm["action"]["std"], post["action.std"], rtol=1e-6)
    npath = tmp_path / "n.json"
    npath.write_text(json.dumps(norm))
    rt = OrtPolicyRuntime(str(DATA / "tiny_policy.onnx"), str(npath))
    s = rng.normal(size=6)
    img = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)
    a = mod._normalize_inputs(norm, s, {"cam": img})
    b = rt.feeds(s, [img])
    np.testing.assert_allclose(a[0], b["observation.state"], atol=1e-6)
    np.testing.assert_allclose(a[1], b["observation.images.cam"], atol=1e-6)


def test_quantize_static_and_fp16_keep_tiny_model_close(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from emb_policies.ort_runtime import OrtPolicyRuntime
    from emb_policies.quantize import onnx_dynamic_quantize, onnx_to_fp16, quantize_onnx_static

    norm = str(DATA / "tiny_policy.normalizer.json")
    ref = OrtPolicyRuntime(str(DATA / "tiny_policy.onnx"), norm)
    rng = np.random.default_rng(0)
    frames = [
        (rng.uniform(-1, 1, 6), [rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)])
        for _ in range(16)
    ]
    feeds = [ref.feeds(s, ims) for s, ims in frames]
    out = {
        "static": tmp_path / "s.onnx",
        "dynamic": tmp_path / "d.onnx",
        "fp16": tmp_path / "h.onnx",
    }
    quantize_onnx_static(str(DATA / "tiny_policy.onnx"), str(out["static"]), feeds, method="minmax")
    onnx_dynamic_quantize(str(DATA / "tiny_policy.onnx"), str(out["dynamic"]))
    onnx_to_fp16(str(DATA / "tiny_policy.onnx"), str(out["fp16"]))
    for _name, path in out.items():
        rt = OrtPolicyRuntime(str(path), norm)
        err = max(float(np.abs(rt.infer(s, ims) - ref.infer(s, ims)).max()) for s, ims in frames)
        assert err < 0.1, (_name, err)
    # 回归：minmax 的滑动平均会截断激活范围（2026-10-30 发现，误差 1.80 vs 0.02）
    quantize_onnx_static(
        str(DATA / "tiny_policy.onnx"), str(tmp_path / "ma.onnx"), feeds, moving_average=True
    )
    rt = OrtPolicyRuntime(str(tmp_path / "ma.onnx"), norm)
    err_ma = max(float(np.abs(rt.infer(s, ims) - ref.infer(s, ims)).max()) for s, ims in frames)
    assert err_ma > 0.5
    with pytest.raises(ValueError, match="method"):
        quantize_onnx_static(
            str(DATA / "tiny_policy.onnx"), str(tmp_path / "x.onnx"), feeds, method="bad"
        )
