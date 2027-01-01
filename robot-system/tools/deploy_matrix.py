#!/usr/bin/env python3
"""部署矩阵：量化变体 → 离线误差 → 延迟基准（learning-deploy-plan C4 / C5）。

    P=$EMB_TRAIN_PY  # source tools/env.sh
    M=$EMB_DATA_DIR/models/act_living_room
    # 1) 由 FP32 模型生成变体：FP16、INT8 动态、INT8 静态（minmax / entropy / percentile），校准帧取训练集
    $P tools/deploy_matrix.py quantize --fp32 $M/act_fp32.onnx --calib-dataset $EMB_DATA_DIR/lerobot/living_room_v2_train
    # 2) 离线误差：测试集帧上各变体与 FP32 的动作差（弧度，反归一化后）
    $P tools/deploy_matrix.py offline --dir $M --dataset $EMB_DATA_DIR/lerobot/living_room_v2_test
    # 2b) 混合精度：只量化 Conv（视觉骨干）或只量化 MatMul / Gemm（Transformer）
    $P tools/deploy_matrix.py mixed --fp32 $M/act_fp32.onnx --calib-dataset $EMB_DATA_DIR/lerobot/living_room_v2_train
    # 3) 延迟：每个变体 × 实现（cpp / python）× 线程数 × 设备，单次前向 P50 / P99
    $P tools/deploy_matrix.py bench --dir $M --dataset $EMB_DATA_DIR/lerobot/living_room_v2_test

所有变体共用 FP32 导出时写的 `act_fp32.normalizer.json`（前后处理不随量化变化）。结果写 `<dir>/deploy_matrix.json`
（按子命令分段，重复运行会覆盖对应段），`--md` 打印 Markdown 表。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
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
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np

FP32 = "act_fp32.onnx"
NORM = "act_fp32.normalizer.json"
VARIANTS = {
    "fp32": FP32,
    "fp16": "act_fp16.onnx",
    "int8_dynamic": "act_int8_dynamic.onnx",
    "int8_static_minmax": "act_int8_static_minmax.onnx",
    "int8_static_entropy": "act_int8_static_entropy.onnx",
    "int8_static_percentile": "act_int8_static_percentile.onnx",
    # 混合精度（C6）：只量化一部分算子，其余保持 FP32
    "int8_conv_only": "act_int8_conv_only.onnx",
    "int8_matmul_only": "act_int8_matmul_only.onnx",
    # 2026-10-30 的旧产物：minmax 校准开了滑动平均（CalibMovingAverage），保留作对照
    "int8_static_minmax_ma": "act_int8_static_minmax_ma.onnx",
    "int8_conv_only_ma": "act_int8_conv_only_ma.onnx",
    "int8_matmul_only_ma": "act_int8_matmul_only_ma.onnx",
}
MIXED = {"int8_conv_only": ["Conv"], "int8_matmul_only": ["MatMul", "Gemm"]}


def load_frames(dataset: str, cams: list[str], n: int) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """数据集里均匀取 n 帧：(state 弧度, [按 cams 顺序的 HWC uint8])。"""
    from export_onnx import _dataset_samples

    return [(s, [ims[c] for c in cams]) for s, ims in _dataset_samples(Path(dataset), cams, n)]


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _update(path: Path, key: str, value: Any) -> None:
    data = json.loads(path.read_text()) if path.is_file() else {}
    data[key] = value
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def cmd_quantize(a: argparse.Namespace) -> int:
    from emb_policies.ort_runtime import OrtPolicyRuntime
    from emb_policies.quantize import onnx_dynamic_quantize, onnx_to_fp16, quantize_onnx_static

    fp32 = Path(a.fp32)
    d = fp32.parent
    norm = d / NORM
    rt = OrtPolicyRuntime(str(fp32), str(norm))
    frames = load_frames(a.calib_dataset, rt.image_names, a.calib_samples)
    feeds = [rt.feeds(s, ims) for s, ims in frames]
    made: dict[str, Any] = {}
    t0 = time.perf_counter()
    onnx_to_fp16(str(fp32), str(d / VARIANTS["fp16"]))
    made["fp16"] = {"seconds": round(time.perf_counter() - t0, 1)}
    t0 = time.perf_counter()
    onnx_dynamic_quantize(str(fp32), str(d / VARIANTS["int8_dynamic"]))
    made["int8_dynamic"] = {"seconds": round(time.perf_counter() - t0, 1)}
    for method in a.methods.split(","):
        key = f"int8_static_{method}"
        t0 = time.perf_counter()
        quantize_onnx_static(
            str(fp32),
            str(d / VARIANTS[key]),
            feeds,
            method=method,
            exclude_nodes=[s for s in a.exclude.split(",") if s],
        )
        made[key] = {"seconds": round(time.perf_counter() - t0, 1)}
    for key, rec in made.items():
        rec["size_mb"] = round((d / VARIANTS[key]).stat().st_size / 2**20, 1)
        rec["sha256"] = _sha256(d / VARIANTS[key])
    made["fp32"] = {"size_mb": round(fp32.stat().st_size / 2**20, 1), "sha256": _sha256(fp32)}
    made["calibration"] = {
        "dataset": str(Path(a.calib_dataset).resolve()),
        "samples": len(feeds),
        "moving_average": False,
        "exclude_nodes": [s for s in a.exclude.split(",") if s],
    }
    _update(d / "deploy_matrix.json", "quantize", made)
    print(json.dumps(made, ensure_ascii=False, indent=1))
    return 0


def cmd_mixed(a: argparse.Namespace) -> int:
    """按算子类型分组的混合精度（静态 INT8，minmax）：找出量化敏感的部分（C6）。"""
    from emb_policies.ort_runtime import OrtPolicyRuntime
    from emb_policies.quantize import quantize_onnx_static

    fp32 = Path(a.fp32)
    d = fp32.parent
    rt = OrtPolicyRuntime(str(fp32), str(d / NORM))
    feeds = [
        rt.feeds(s, ims) for s, ims in load_frames(a.calib_dataset, rt.image_names, a.calib_samples)
    ]
    made: dict[str, Any] = {}
    for key, ops in MIXED.items():
        t0 = time.perf_counter()
        quantize_onnx_static(
            str(fp32), str(d / VARIANTS[key]), feeds, method="minmax", op_types=ops
        )
        made[key] = {
            "sha256": _sha256(d / VARIANTS[key]),
            "op_types": ops,
            "seconds": round(time.perf_counter() - t0, 1),
            "size_mb": round((d / VARIANTS[key]).stat().st_size / 2**20, 1),
        }
    _update(d / "deploy_matrix.json", "mixed", made)
    print(json.dumps(made, ensure_ascii=False, indent=1))
    return 0


def cmd_offline(a: argparse.Namespace) -> int:
    from emb_policies.ort_runtime import OrtPolicyRuntime

    d = Path(a.dir)
    norm = str(d / NORM)
    ref_rt = OrtPolicyRuntime(str(d / FP32), norm)
    frames = load_frames(a.dataset, ref_rt.image_names, a.samples)
    refs = [ref_rt.infer(s, ims) for s, ims in frames]
    dim = len(json.loads(Path(norm).read_text())["action"]["mean"])
    out: dict[str, Any] = {"samples": len(frames), "dataset": str(Path(a.dataset).resolve())}
    for key, fname in VARIANTS.items():
        if key == "fp32" or not (d / fname).is_file():
            continue
        providers = ["CUDAExecutionProvider"] if key == "fp16" else ["CPUExecutionProvider"]
        try:
            rt = OrtPolicyRuntime(str(d / fname), norm, providers=providers)
        except Exception as exc:  # FP16 在没有 GPU 版 onnxruntime 时跳过
            out[key] = {"skipped": str(exc)[:200]}
            continue
        if key == "fp16" and "CUDAExecutionProvider" not in rt.providers:
            out[key] = {"skipped": "没有 CUDAExecutionProvider（需要 onnxruntime-gpu）"}
            continue
        errs = np.stack(
            [
                np.abs(rt.infer(s, ims) - r).reshape(-1, dim)
                for (s, ims), r in zip(frames, refs, strict=True)
            ]
        )  # (N, horizon, dim)
        first = errs[:, : a.first_steps, :]
        out[key] = {
            "max_abs_rad": float(errs.max()),
            "mean_abs_rad": float(errs.mean()),
            f"max_abs_rad_first{a.first_steps}": float(first.max()),
            f"mean_abs_rad_first{a.first_steps}": float(first.mean()),
            "per_joint_mean_abs_rad": [float(v) for v in errs.mean(axis=(0, 1))],
        }
    _update(d / "deploy_matrix.json", "offline", out)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def _bench_one(rt: Any, frames: list[Any], warmup: int, iters: int) -> dict[str, float]:
    for i in range(warmup):
        s, ims = frames[i % len(frames)]
        rt.infer(s, ims)
    lat = []
    for i in range(iters):
        s, ims = frames[i % len(frames)]
        t0 = time.perf_counter()
        rt.infer(s, ims)
        lat.append(time.perf_counter() - t0)
    lat_ms = sorted(x * 1000 for x in lat)
    return {
        "p50_ms": round(statistics.median(lat_ms), 2),
        "p99_ms": round(lat_ms[min(len(lat_ms) - 1, int(0.99 * len(lat_ms)))], 2),
        "mean_ms": round(statistics.fmean(lat_ms), 2),
        "throughput_hz": round(1000.0 / statistics.fmean(lat_ms), 1),
        "iters": iters,
    }


def cmd_bench(a: argparse.Namespace) -> int:
    from emb_policies.ort_runtime import OrtPolicyRuntime

    d = Path(a.dir)
    norm = str(d / NORM)
    base = OrtPolicyRuntime(str(d / FP32), norm)
    frames = load_frames(a.dataset, base.image_names, 16)
    rows: list[dict[str, Any]] = []
    only = {v for v in a.variants.split(",") if v}
    for key, fname in VARIANTS.items():
        path = d / fname
        if not path.is_file() or (only and key not in only):
            continue
        for device in a.devices.split(","):
            if device == "cpu" and key == "fp16":
                continue  # CPU 上多数算子没有 FP16 内核，会退回 FP32 并插 Cast，不代表 FP16
            if device == "cuda" and key.startswith("int8"):
                continue  # onnxruntime CUDA EP 不加速 QDQ INT8（需要 TensorRT EP）
            providers = ["CUDAExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
            for impl in a.impls.split(","):
                if impl == "cpp" and device != "cpu":
                    continue  # C++ 运行时目前只链接了 CPU 版 onnxruntime
                for threads in [int(t) for t in a.threads.split(",")]:
                    if device == "cuda" and threads != 1:
                        continue
                    row: dict[str, Any] = {
                        "variant": key,
                        "device": device,
                        "impl": impl,
                        "threads": threads,
                    }
                    try:
                        if impl == "cpp":
                            import emb_runtime_py

                            rt: Any = emb_runtime_py.PolicyRuntime(str(path), "onnx", norm, threads)
                        else:
                            rt = OrtPolicyRuntime(str(path), norm, threads, providers)
                            if device == "cuda" and "CUDAExecutionProvider" not in rt.providers:
                                raise RuntimeError("没有 CUDAExecutionProvider")
                        row.update(_bench_one(rt, frames, a.warmup, a.iters))
                    except Exception as exc:
                        row["skipped"] = str(exc)[:200]
                    rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
    info = {"cpu": _cpu_name(), "rows": rows}
    _update(d / "deploy_matrix.json", f"bench_{a.tag}" if a.tag else "bench", info)
    return 0


def cmd_bench_interleaved(a: argparse.Namespace) -> int:
    """交替测延迟：每一轮把所有变体各跑一次（C++ 运行时），机器负载、温度的漂移对各变体一样。

    分开跑的 `bench` 在开发机上不可靠：同一个 FP32 模型两次相隔一天测得 p50 81 ms 和 36 ms（2026-10-31）。
    """
    import emb_runtime_py

    d = Path(a.dir)
    norm = str(d / NORM)
    keys = [k for k in (a.variants.split(",") if a.variants else VARIANTS) if k != "fp16"]
    keys = [k for k in keys if (d / VARIANTS[k]).is_file()]
    rts = {
        k: emb_runtime_py.PolicyRuntime(str(d / VARIANTS[k]), "onnx", norm, a.threads) for k in keys
    }
    frames = load_frames(a.dataset, list(rts[keys[0]].image_names), 16)
    lat: dict[str, list[float]] = {k: [] for k in keys}
    for i in range(a.warmup + a.iters):
        s, ims = frames[i % len(frames)]
        for k in keys:
            t0 = time.perf_counter()
            rts[k].infer(s, ims)
            if i >= a.warmup:
                lat[k].append((time.perf_counter() - t0) * 1000)
    rows = []
    for k in keys:
        x = sorted(lat[k])
        rows.append(
            {
                "variant": k,
                "impl": "cpp",
                "threads": a.threads,
                "p50_ms": round(statistics.median(x), 2),
                "p99_ms": round(x[min(len(x) - 1, int(0.99 * len(x)))], 2),
                "iters": len(x),
            }
        )
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    key = f"bench_interleaved_t{a.threads}"
    _update(d / "deploy_matrix.json", key, {"cpu": _cpu_name(), "rows": rows})
    return 0


def cmd_bench_torch(a: argparse.Namespace) -> int:
    """PyTorch 直接前向的延迟（GPU FP32 / FP16、CPU FP32），作为 ONNX Runtime 的对照。

    onnxruntime-gpu 1.31 在本机（GTX 1060 + 驱动 CUDA 13）加载不出 CUDA EP，GPU 数字只能来自 PyTorch。
    """
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy

    from emb_policies.ort_runtime import OrtPolicyRuntime

    d = Path(a.dir)
    rt = OrtPolicyRuntime(str(d / FP32), str(d / NORM))
    frames = load_frames(a.dataset, rt.image_names, 16)
    names = ["observation.state", *[f"observation.images.{c}" for c in rt.image_names]]
    feeds = [rt.feeds(s, ims) for s, ims in frames]
    rows: list[dict[str, Any]] = []
    for device, dtype in (("cuda", torch.float32), ("cuda", torch.float16), ("cpu", torch.float32)):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        if device == "cpu":
            torch.set_num_threads(4)
        # FP16 用 autocast（混合精度）：ACT 前向里有按 float32 新建的张量（如推理时的零潜变量），整模型 .half() 跑不通
        policy = ACTPolicy.from_pretrained(a.pretrained).to(device=device).eval()

        def run(
            f: dict[str, np.ndarray], p: Any = policy, dev: str = device, dt: Any = dtype
        ) -> Any:
            ims = [torch.from_numpy(f[n]).to(dev) for n in names[1:]]
            batch = {"observation.state": torch.from_numpy(f[names[0]]).to(dev)}
            batch["observation.images"] = ims  # type: ignore[assignment]
            with (
                torch.inference_mode(),
                torch.autocast(dev, dtype=dt, enabled=dt == torch.float16),
            ):
                out = p.model(batch)[0]
            if dev == "cuda":
                torch.cuda.synchronize()
            return out

        for i in range(a.warmup):
            run(feeds[i % len(feeds)])
        lat = []
        for i in range(a.iters):
            t0 = time.perf_counter()
            run(feeds[i % len(feeds)])
            lat.append((time.perf_counter() - t0) * 1000)
        lat.sort()
        row = {
            "variant": f"torch_{'fp16' if dtype == torch.float16 else 'fp32'}",
            "device": device,
            "impl": "pytorch",
            "threads": 4 if device == "cpu" else 1,
            "p50_ms": round(statistics.median(lat), 2),
            "p99_ms": round(lat[min(len(lat) - 1, int(0.99 * len(lat)))], 2),
            "mean_ms": round(statistics.fmean(lat), 2),
            "throughput_hz": round(1000.0 / statistics.fmean(lat), 1),
            "iters": a.iters,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del policy
        if device == "cuda":
            torch.cuda.empty_cache()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    _update(d / "deploy_matrix.json", "bench_torch", {"gpu": gpu, "cpu": _cpu_name(), "rows": rows})
    return 0


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize")
    q.add_argument("--fp32", required=True)
    q.add_argument("--calib-dataset", required=True)
    q.add_argument("--calib-samples", type=int, default=64)
    q.add_argument("--methods", default="minmax,entropy,percentile")
    q.add_argument("--exclude", default="", help="保持浮点的节点名（逗号分隔）")
    o = sub.add_parser("offline")
    o.add_argument("--dir", required=True)
    o.add_argument("--dataset", required=True)
    o.add_argument("--samples", type=int, default=64)
    o.add_argument(
        "--first-steps", type=int, default=30, help="另算动作块前 N 步（实际执行的部分）"
    )
    b = sub.add_parser("bench")
    b.add_argument("--dir", required=True)
    b.add_argument("--dataset", required=True)
    b.add_argument("--impls", default="cpp,python")
    b.add_argument("--variants", default="", help="只测这些变体（逗号分隔，默认全部）")
    b.add_argument("--threads", default="1,4")
    b.add_argument("--devices", default="cpu")
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--iters", type=int, default=200)
    b.add_argument("--tag", default="", help="结果段名后缀（如 gpu）")
    bi = sub.add_parser("bench-interleaved", help="各变体交替测（推荐；分开测受机器负载漂移影响）")
    bi.add_argument("--dir", required=True)
    bi.add_argument("--dataset", required=True)
    bi.add_argument("--variants", default="")
    bi.add_argument("--threads", type=int, default=4)
    bi.add_argument("--warmup", type=int, default=10)
    bi.add_argument("--iters", type=int, default=200)
    mx = sub.add_parser("mixed")
    mx.add_argument("--fp32", required=True)
    mx.add_argument("--calib-dataset", required=True)
    mx.add_argument("--calib-samples", type=int, default=64)
    t = sub.add_parser("bench-torch")
    t.add_argument("--dir", required=True)
    t.add_argument("--pretrained", required=True)
    t.add_argument("--dataset", required=True)
    t.add_argument("--warmup", type=int, default=10)
    t.add_argument("--iters", type=int, default=200)
    a = ap.parse_args(argv)
    cmds = {
        "quantize": cmd_quantize,
        "offline": cmd_offline,
        "bench": cmd_bench,
        "bench-torch": cmd_bench_torch,
        "mixed": cmd_mixed,
        "bench-interleaved": cmd_bench_interleaved,
    }
    return cmds[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
