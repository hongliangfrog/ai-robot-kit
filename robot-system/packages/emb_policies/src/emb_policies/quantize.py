"""训练后量化（模型全链路 M5）：numpy 参考实现 + 误差报告；ONNX Runtime 量化适配。

- `quantize_weight(w, per_channel=True)`：对称 INT8（scale = max|w| / 127），按输出通道；返回 (int8, scale)；
- `dequantize`；`weight_error(w)`：量化前后的相对误差；
- `Calibrator`：跑校准集收集每层激活的范围（min/max 或百分位 99.99，抗离群），得到激活 scale；
- `QuantizedMLP`：把 `distill.MLP` 量化成 INT8 权重 + 激活量化推理（模拟整数算术：int8 × int8 → int32 累加 → 反量化），
  用来**在上机前**评估量化带来的动作误差；
- `onnx_dynamic_quantize` / `quantize_onnx_static` / `onnx_to_fp16`：调用 onnxruntime（仅在工具中使用，函数内导入）。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def quantize_weight(
    w: np.ndarray, per_channel: bool = True, axis: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(w, np.float32)
    if per_channel and w.ndim >= 2:
        red = tuple(i for i in range(w.ndim) if i != axis)
        m = np.max(np.abs(w), axis=red, keepdims=True)
    else:
        m = np.max(np.abs(w), keepdims=True)
    scale = np.maximum(m, 1e-12) / 127.0
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    out: np.ndarray = q.astype(np.float32) * scale
    return out


def weight_error(w: np.ndarray, per_channel: bool = True) -> float:
    q, s = quantize_weight(w, per_channel)
    w = np.asarray(w, np.float32)
    return float(np.linalg.norm(dequantize(q, s) - w) / max(float(np.linalg.norm(w)), 1e-12))


@dataclass
class Calibrator:
    percentile: float = 99.99
    ranges: dict[str, list[float]] = field(default_factory=dict)
    _samples: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def observe(self, name: str, x: np.ndarray) -> None:
        a = np.abs(np.asarray(x, np.float32)).ravel()
        self._samples.setdefault(name, []).append(
            a if a.size <= 4096 else np.random.default_rng(0).choice(a, 4096)
        )

    def scales(self) -> dict[str, float]:
        out = {}
        for k, v in self._samples.items():
            a = np.concatenate(v)
            out[k] = float(max(np.percentile(a, self.percentile), 1e-8) / 127.0)
        return out


def _q_act(x: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.round(x / scale), -127, 127).astype(np.int8)


@dataclass
class QuantizedMLP:
    """INT8 权重 + INT8 激活（每层输入量化），int32 累加后反量化 + 偏置（浮点）。"""

    layers: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, float]
    ]  # (Wq int8 [out,in], w_scale [out,1], b, x_scale)
    activation: str = "relu"
    out_mean: np.ndarray | None = None
    out_std: np.ndarray | None = None
    in_mean: np.ndarray | None = None
    in_std: np.ndarray | None = None

    @staticmethod
    def from_mlp(mlp: Any, calib_inputs: Iterable[np.ndarray]) -> QuantizedMLP:
        cal = Calibrator()
        for x in calib_inputs:
            h = mlp.normalize_in(np.asarray(x, np.float32).reshape(1, -1))
            for i, (W, b) in enumerate(zip(mlp.W, mlp.b)):
                cal.observe(f"x{i}", h)
                h = h @ W + b
                if i < len(mlp.W) - 1:
                    h = np.maximum(h, 0.0)
        sc = cal.scales()
        layers = []
        for i, (W, b) in enumerate(zip(mlp.W, mlp.b)):
            q, s = quantize_weight(W.T, per_channel=True, axis=0)  # [out, in]
            layers.append((q, s.reshape(-1, 1), b.astype(np.float32), sc[f"x{i}"]))
        return QuantizedMLP(layers, "relu", mlp.out_mean, mlp.out_std, mlp.in_mean, mlp.in_std)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, np.float32).reshape(-1, self.layers[0][0].shape[1])  # 第一层 [out, in]
        if self.in_mean is not None and self.in_std is not None:
            h = (h - self.in_mean) / self.in_std
        for i, (q, ws, b, xs) in enumerate(self.layers):
            xq = _q_act(h, xs).astype(np.int32)
            acc = xq @ q.astype(np.int32).T  # int32 累加
            h = acc.astype(np.float32) * (xs * ws.reshape(1, -1)) + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        if self.out_mean is not None and self.out_std is not None:
            h = h * self.out_std + self.out_mean
        return h

    def size_bytes(self) -> int:
        return int(sum(q.nbytes + ws.nbytes + b.nbytes + 4 for q, ws, b, _ in self.layers))

    def save(self, path: str) -> None:
        """npz（不用 pickle：加载来源不明的 pickle 等于执行任意代码）。"""
        arrs: dict[str, Any] = {"n_layers": np.array(len(self.layers))}
        for i, (q, ws, b, xs) in enumerate(self.layers):
            arrs[f"q{i}"], arrs[f"ws{i}"], arrs[f"b{i}"], arrs[f"xs{i}"] = (
                q,
                ws,
                b,
                np.array(xs, np.float32),
            )
        for k in ("in_mean", "in_std", "out_mean", "out_std"):
            if getattr(self, k) is not None:
                arrs[k] = getattr(self, k)
        with open(path, "wb") as f:
            np.savez(f, **arrs)

    @staticmethod
    def load(path: str) -> QuantizedMLP:
        d = np.load(path, allow_pickle=False)
        n = int(d["n_layers"])
        layers = [(d[f"q{i}"], d[f"ws{i}"], d[f"b{i}"], float(d[f"xs{i}"])) for i in range(n)]
        g = {k: d[k] if k in d else None for k in ("out_mean", "out_std", "in_mean", "in_std")}
        return QuantizedMLP(layers, "relu", g["out_mean"], g["out_std"], g["in_mean"], g["in_std"])


def onnx_dynamic_quantize(src: str, dst: str, op_types: Iterable[str] | None = None) -> None:
    """ONNX 动态 INT8 量化（权重离线量化，激活在运行时按张量算 scale）。只在工具中调用；需要 onnxruntime。"""
    from onnxruntime.quantization import (
        QuantType,
        quantize_dynamic,
    )

    quantize_dynamic(
        src,
        dst,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=list(op_types) if op_types else None,
    )


def quantize_onnx_static(
    src: str,
    dst: str,
    feeds: list[dict[str, np.ndarray]],
    per_channel: bool = True,
    method: str = "minmax",
    exclude_nodes: Iterable[str] = (),
    op_types: Iterable[str] | None = None,
    preprocess: bool = True,
    moving_average: bool = False,
) -> str:
    """ONNX 静态 INT8 量化（QDQ 格式，权重 S8 按通道，激活 U8 按张量；learning-deploy-plan C4）。

    `feeds`：校准样本（每个是"输入名 → 已归一化数组"）；`method`：minmax / entropy / percentile；
    `exclude_nodes`：保持浮点的节点名（敏感层，混合精度）。x86 无 VNNI 的 CPU 上 U8S8 是 onnxruntime 推荐组合。
    `preprocess`：先做 onnxruntime 的量化前处理（符号形状推断 + 图优化），量化结果更稳定。
    `moving_average`：minmax 校准时对各样本的 min / max 取滑动平均（onnxruntime 的 CalibMovingAverage）。
    默认关：滑动平均会让范围小于校准集的真实极值，激活被截断。2026-10-30 实测：小测试模型最大误差 1.80 → 0.02；
    ACT 的 minmax 结果在此之前用的是滑动平均（见 docs/experiments/2026-10-30-act-living-room.md §3.3）。
    """
    import os
    import tempfile

    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    methods = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    if method not in methods:
        raise ValueError(f"method 只能是 {sorted(methods)}：{method}")
    if not feeds:
        raise ValueError("校准样本为空")

    class _Reader(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self._it = iter(feeds)

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self._it, None)

    model_in = src
    tmp = None
    if preprocess:
        fd, tmp = tempfile.mkstemp(suffix=".onnx")
        os.close(fd)
        quant_pre_process(src, tmp, skip_symbolic_shape=False)
        model_in = tmp
    try:
        quantize_static(
            model_in,
            dst,
            _Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=per_channel,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=methods[method],
            nodes_to_exclude=list(exclude_nodes),
            op_types_to_quantize=list(op_types) if op_types else None,
            extra_options={"CalibMovingAverage": bool(moving_average) and method == "minmax"},
        )
    finally:
        if tmp:
            os.unlink(tmp)
    return dst


def onnx_to_fp16(src: str, dst: str) -> str:
    """权重和中间计算转 FP16，输入输出保持 FP32（GPU 推理用；CPU 上多数算子没有 FP16 内核）。"""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(src)
    onnx.save(convert_float_to_float16(model, keep_io_types=True), dst)
    return dst
