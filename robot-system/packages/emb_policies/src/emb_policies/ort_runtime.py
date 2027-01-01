"""ONNX Runtime 的 Python 实现，与 C++ `emb_runtime.PolicyRuntime` 接口和前后处理一致（learning-deploy-plan C2）。

用途：
- 不编译 C++ 也能闭环评测 ONNX 模型（FP32 / FP16 / INT8 都走这里）；
- 作为 C++ 运行时的对照组：同一个 `.onnx` 和 `normalizer.json`，两边的输出应逐项一致。

前处理（与 `emb_runtime/src/policy_runtime.cpp`、`image.cpp` 相同）：
- 状态：(x - mean) / max(std, eps)；
- 图像：HWC uint8 → 双线性缩放到 (out_h, out_w)（尺寸相同时跳过）→ 除以 255 → 按通道 (x - mean) / std → CHW；
- 输出：(1, horizon * action_dim)，按 action 的 mean / std 逐维反归一化（维度按 action_dim 循环）。

onnxruntime 只在本模块导入（tools/layers.yaml）。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_policies.preprocess import resize_bilinear

try:
    import onnxruntime as ort
except ImportError as exc:
    raise ImportError("需要 onnxruntime（训练环境：tools/setup_train_env.sh）") from exc


class OrtPolicyRuntime:
    """`emb_runtime_py.PolicyRuntime` 的 Python 等价物：`infer(state, images)` → 反归一化后的展平动作。"""

    def __init__(
        self,
        model_path: str,
        normalizer_path: str,
        threads: int = 1,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(model_path), opts, providers=list(providers))
        norm = json.loads(Path(normalizer_path).read_text(encoding="utf-8"))
        s, a = norm["state"], norm["action"]
        self._s_mean = np.asarray(s["mean"], np.float64)
        self._s_scale = np.maximum(np.asarray(s["std"], np.float64), float(s.get("eps", 1e-8)))
        self._a_mean = np.asarray(a["mean"], np.float64)
        self._a_scale = np.maximum(np.asarray(a["std"], np.float64), float(a.get("eps", 1e-8)))
        self._images: dict[str, dict[str, Any]] = dict(norm.get("images") or {})
        self._inputs = [i.name for i in self._sess.get_inputs()]
        self._input_dtypes = {
            i.name: (np.float16 if "float16" in i.type else np.float32)
            for i in self._sess.get_inputs()
        }
        for name in self._inputs:
            if name == "observation.state":
                continue
            cam = name.removeprefix("observation.images.")
            if cam not in self._images:
                raise ConfigError(f"模型需要相机 {cam}，但归一化文件没有它的预处理参数")
        out = self._sess.get_outputs()[0]
        self._out_name = out.name
        self._output_dim = int(np.prod([d for d in out.shape[1:] if isinstance(d, int)]))
        if self._output_dim % len(self._a_mean):
            raise ConfigError("模型输出维度应为动作维度的整数倍（horizon * action_dim）")

    @property
    def image_names(self) -> list[str]:
        return list(self._images)

    @property
    def state_dim(self) -> int:
        return int(self._s_mean.shape[0])

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def providers(self) -> list[str]:
        return list(self._sess.get_providers())

    def reset(self) -> None:
        return None

    def _image(self, cam: str, img: np.ndarray) -> np.ndarray:
        p = self._images[cam]
        h = int(p.get("out_h") or img.shape[0])
        w = int(p.get("out_w") or img.shape[1])
        x = np.asarray(img, np.float32)
        if x.shape[:2] != (h, w):
            x = resize_bilinear(x, h, w)
        x = x / np.float32(255.0)
        mean = np.asarray(p.get("mean", [0.0, 0.0, 0.0]), np.float32)
        std = np.asarray(p.get("std", [1.0, 1.0, 1.0]), np.float32)
        out: np.ndarray = ((x - mean) / std).transpose(2, 0, 1)[None]
        return out

    def feeds(self, state: np.ndarray, images: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
        """模型输入（已归一化）。量化校准和基准测试复用。"""
        st = np.asarray(state, np.float64)
        if st.shape != self._s_mean.shape:
            raise ValidationError(f"状态维度应为 {self._s_mean.shape[0]}，实际 {st.shape}")
        if len(images) != len(self._images):
            raise ValidationError(f"图像路数应为 {len(self._images)}，实际 {len(images)}")
        by_cam = dict(zip(self._images, images, strict=True))
        out: dict[str, np.ndarray] = {}
        for name in self._inputs:
            if name == "observation.state":
                x = ((st - self._s_mean) / self._s_scale)[None]
            else:
                cam = name.removeprefix("observation.images.")
                x = self._image(cam, by_cam[cam])
            out[name] = np.ascontiguousarray(x, dtype=self._input_dtypes[name])
        return out

    def infer(self, state: np.ndarray, images: Sequence[np.ndarray] = ()) -> np.ndarray:
        y = self._sess.run([self._out_name], self.feeds(state, images))[0]
        flat = np.asarray(y, np.float64).reshape(-1)
        d = len(self._a_mean)
        res: np.ndarray = (flat.reshape(-1, d) * self._a_scale + self._a_mean).reshape(-1)
        return res
