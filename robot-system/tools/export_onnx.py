#!/usr/bin/env python3
"""把 LeRobot ACT 策略导出为 ONNX，并做 PyTorch / ONNX Runtime 数值一致性检查（learning-deploy-plan C1）。

    $EMB_TRAIN_PY tools/export_onnx.py \\
        --pretrained $EMB_DATA_DIR/runs/act_living_room/train/checkpoints/last/pretrained_model \\
        --out $EMB_DATA_DIR/models/act_living_room/act_fp32.onnx

输出（与 `emb_runtime` 的 `PolicyRuntime::create` 约定一致）：
- `<out>.onnx`：输入 `observation.state` (1, state_dim)、`observation.images.<相机>` (1, 3, H, W)，均为**已归一化**的值；
  输出 `action` (1, chunk_size * action_dim)，**归一化空间**（反归一化在运行时做）；
- `<out 去掉 .onnx>.normalizer.json`：状态 / 动作的 mean、std 与每路相机的预处理参数
  （除以 255 后按通道减均值除标准差；LeRobot 训练时图像用 ImageNet 统计量）；
- `<out 去掉 .onnx>.parity.json`：PyTorch 与 ONNX Runtime 输出的最大绝对误差，超过 `--tol` 时退出码 1。

归一化统计量取自权重目录里的 `policy_preprocessor_step_*_normalizer_processor.safetensors` 与
`policy_postprocessor_step_*_unnormalizer_processor.safetensors`（lerobot >= 0.4 把归一化从策略里拆到了处理器）。

一致性检查用真实输入：`--dataset-root` 给出时从数据集里取帧（经过与运行时相同的归一化），否则用随机输入。
只支持 ACT（`predict_action_chunk` 为确定性前向；推理时不走 VAE 编码器）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# HuggingFace 缓存（datasets 会把 parquet 转成 arrow 缓存，几 GB）跟数据放在一起（$EMB_DATA_DIR/hf_cache），
# 不落到 ~/.cache：2026-10-30 一次写了 2.2 GB 到系统盘，导致别的仓库的磁盘预检失败
os.environ.setdefault(
    "HF_HOME", str(Path(os.environ.get("EMB_DATA_DIR", str(Path.home() / "emb_data"))) / "hf_cache")
)

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))


def _file_sha256(path: Path) -> str:
    import hashlib

    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stats(pretrained: Path, pattern: str) -> dict[str, Any]:
    from safetensors.numpy import load_file  # numpy 版：不需要 torch，测试里也能用

    files = sorted(pretrained.glob(pattern))
    if not files:
        raise SystemExit(f"{pretrained} 下没有 {pattern}（需要 lerobot >= 0.4 保存的处理器）")
    return dict(load_file(str(files[0])))


def _norm_entry(st: dict[str, Any], key: str, eps: float) -> dict[str, Any]:
    return {
        "mean": [float(v) for v in st[f"{key}.mean"].flatten()],
        "std": [float(v) for v in st[f"{key}.std"].flatten()],
        "eps": eps,
    }


def build_normalizer(
    pretrained: Path, cams: list[str], image_hw: tuple[int, int]
) -> dict[str, Any]:
    pre = _stats(pretrained, "policy_preprocessor_step_*_normalizer_processor.safetensors")
    post = _stats(pretrained, "policy_postprocessor_step_*_unnormalizer_processor.safetensors")
    cfg = json.loads((pretrained / "policy_preprocessor.json").read_text())
    eps = 1e-8
    for step in cfg.get("steps", []):
        if step.get("registry_name") == "normalizer_processor":
            eps = float(step.get("config", {}).get("eps", eps))
    return {
        "state": _norm_entry(pre, "observation.state", eps),
        "action": _norm_entry(post, "action", eps),
        "images": {
            c: {
                "out_h": image_hw[0],
                "out_w": image_hw[1],
                "mean": [float(v) for v in pre[f"observation.images.{c}.mean"].flatten()],
                "std": [float(v) for v in pre[f"observation.images.{c}.std"].flatten()],
            }
            for c in cams
        },
    }


def _normalize_inputs(norm: dict[str, Any], state: Any, images: dict[str, Any]) -> list[Any]:
    """与 emb_runtime PolicyRuntime::infer 相同的前处理：state (D,) 弧度，images HWC uint8。"""
    import numpy as np

    s = norm["state"]
    x = (np.asarray(state, np.float64) - s["mean"]) / np.maximum(s["std"], s["eps"])
    out = [x.astype(np.float32)[None]]
    for cam, p in norm["images"].items():
        img = np.asarray(images[cam], np.float32).transpose(2, 0, 1) / 255.0
        mean = np.asarray(p["mean"], np.float32)[:, None, None]
        std = np.asarray(p["std"], np.float32)[:, None, None]
        out.append(((img - mean) / std)[None].astype(np.float32))
    return out


def _dataset_samples(root: Path, cams: list[str], n: int) -> list[tuple[Any, dict[str, Any]]]:
    """从 LeRobot 数据集均匀取 n 帧：(state, {相机: HWC uint8})。"""
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id="local/parity", root=root)
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    out = []
    for i in idx:
        item = ds[int(i)]
        imgs = {
            c: (item[f"observation.images.{c}"].numpy().transpose(1, 2, 0) * 255.0)
            .round()
            .clip(0, 255)
            .astype(np.uint8)
            for c in cams
        }
        out.append((item["observation.state"].numpy().astype(np.float64), imgs))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--out", required=True, help="输出 .onnx 路径")
    ap.add_argument("--dataset-root", default="", help="一致性检查取真实帧的 LeRobot 数据集")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args(argv)

    import numpy as np
    import onnxruntime as ort
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy

    pretrained = Path(args.pretrained)
    policy = ACTPolicy.from_pretrained(str(pretrained)).to("cpu").eval()
    cfg = policy.config
    cams = [k.removeprefix("observation.images.") for k in cfg.image_features]
    state_dim = int(cfg.robot_state_feature.shape[0])
    action_dim = int(cfg.action_feature.shape[0])
    hw = tuple(int(v) for v in next(iter(cfg.image_features.values())).shape[1:3])

    class Exportable(torch.nn.Module):
        """归一化空间里的确定性前向：(state, *images) → (1, chunk * action_dim)。"""

        def __init__(self, p: Any) -> None:
            super().__init__()
            self.p = p

        def forward(self, state: Any, *images: Any) -> Any:
            batch = {"observation.state": state, "observation.images": list(images)}
            actions = self.p.model(batch)[0]
            return actions.reshape(actions.shape[0], -1)

    model = Exportable(policy).eval()
    input_names = ["observation.state", *[f"observation.images.{c}" for c in cams]]
    dummy = (torch.zeros(1, state_dim), *[torch.zeros(1, 3, *hw) for _ in cams])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            input_names=input_names,
            output_names=["action"],
            opset_version=args.opset,
            dynamo=False,
        )

    norm = build_normalizer(pretrained, cams, hw)  # type: ignore[arg-type]
    stem = out_path.with_suffix("")
    stem.with_suffix(".normalizer.json").write_text(json.dumps(norm, indent=1), encoding="utf-8")

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    if args.dataset_root:
        samples = _dataset_samples(Path(args.dataset_root), cams, args.samples)
        feeds = [_normalize_inputs(norm, s, ims) for s, ims in samples]
        source = "dataset"
    else:
        rng = np.random.default_rng(0)
        feeds = [
            [rng.normal(size=(1, state_dim)).astype(np.float32)]
            + [rng.normal(size=(1, 3, *hw)).astype(np.float32) for _ in cams]
            for _ in range(args.samples)
        ]
        source = "random"
    worst, worst_rad = 0.0, 0.0
    a_std = np.maximum(norm["action"]["std"], norm["action"]["eps"])
    for f in feeds:
        with torch.inference_mode():
            a = model(*[torch.from_numpy(x) for x in f]).numpy()
        b = sess.run(["action"], dict(zip(input_names, f, strict=True)))[0]
        worst = max(worst, float(np.max(np.abs(a - b))))
        # 反归一化后的误差（弧度）：运行时真正下发的量
        d = (a - b).reshape(-1, action_dim) * a_std
        worst_rad = max(worst_rad, float(np.max(np.abs(d))))
    result = {
        "max_abs_error": worst,
        "max_abs_error_rad": worst_rad,
        "tolerance": args.tol,
        "samples": len(feeds),
        "input_source": source,
        "chunk_size": int(cfg.chunk_size),
        "action_dim": action_dim,
        "output_dim": int(cfg.chunk_size) * action_dim,
        "inputs": input_names,
        "opset": args.opset,
        "passed": worst <= args.tol,
        "onnx_sha256": _file_sha256(out_path),
        "pretrained_sha256": _file_sha256(pretrained / "model.safetensors"),
    }
    stem.with_suffix(".parity.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
