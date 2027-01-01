"""C++ 部署运行时（emb_runtime）包装成 `Policy`。

需要先编译 pybind11 绑定（`EMB_RUNTIME_BUILD_PYTHON=ON`），生成的模块名为 `emb_runtime_py`；
`impl: python` 时改用同一套前后处理的 ONNX Runtime Python 实现（`emb_policies.ort_runtime`，对照组）。配置中把 `policy.type` 换成 `runtime` 即可切换到 C++ 推理，
评测流程和上层代码不改（方案 8.0.11）。

前后处理（状态归一化、图像缩放与归一化、动作反归一化）全部在 C++ 中完成，
与训练时的 Python 实现（`emb_policies.normalizer`、`emb_policies.preprocess`）通过黄金用例保持一致。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.interfaces import PolicySpec
from emb_core.registry import BuildContext
from emb_core.types import ActionChunk, Observation


class RuntimePolicy:
    """C++ 运行时推理后端。

    - 状态：`state_keys` 中各臂关节位置 + `feature_keys` 中的附加特征，按顺序拼接；
    - 图像：运行时按归一化文件中的相机名顺序要求图像（`image_names`），从观测中按名取出 RGB 帧。
    """

    def __init__(
        self,
        model_path: str,
        backend: str,
        action_names: Sequence[str],
        state_keys: Sequence[str] = ("main",),
        feature_keys: Sequence[str] = (),
        normalizer_path: str | None = None,
        horizon: int = 1,
        dt_s: float = 0.1,
        runtime: Any = None,
        impl: str = "cpp",
        threads: int = 1,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        """`impl`：`cpp`（C++ 运行时，pybind11 绑定）或 `python`（同一套前后处理的 ONNX Runtime Python 实现，
        `emb_policies.ort_runtime`，只支持 `backend: onnx`）。`threads`：推理线程数。"""
        if runtime is None and impl == "python":
            if backend != "onnx":
                raise ConfigError("impl: python 只支持 backend: onnx")
            if not normalizer_path:
                raise ConfigError("impl: python 需要 normalizer_path")
            from emb_policies.ort_runtime import OrtPolicyRuntime

            runtime = OrtPolicyRuntime(model_path, normalizer_path, threads, providers)
        elif runtime is None and impl == "cpp":
            try:
                import emb_runtime_py
            except ImportError as exc:
                raise ConfigError(
                    "未找到 C++ 运行时 Python 绑定 emb_runtime_py；请用 EMB_RUNTIME_BUILD_PYTHON=ON 编译"
                ) from exc
            runtime = emb_runtime_py.PolicyRuntime(
                model_path, backend, normalizer_path or "", int(threads)
            )
        elif runtime is None:
            raise ConfigError(f"impl 只能是 cpp 或 python：{impl}")
        self._runtime: Any = runtime
        self._state_keys = tuple(state_keys)
        self._feature_keys = tuple(feature_keys)
        self._image_names: tuple[str, ...] = tuple(getattr(runtime, "image_names", ()))
        self._spec = PolicySpec(
            action_names=tuple(action_names),
            image_keys=self._image_names,
            feature_keys=self._feature_keys,
            horizon=int(horizon),
            dt_s=float(dt_s),
        )
        expected = int(
            getattr(runtime, "output_dim", self._spec.horizon * len(self._spec.action_names))
        )
        if expected != self._spec.horizon * len(self._spec.action_names):
            raise ConfigError(
                f"模型输出维度 {expected} ≠ horizon {self._spec.horizon} × 动作维度 {len(self._spec.action_names)}"
            )

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> RuntimePolicy:
        params = dict(cfg)
        params["model_path"] = str(ctx.resolve_path(params["model_path"]))
        if params.get("normalizer_path"):
            params["normalizer_path"] = str(ctx.resolve_path(params["normalizer_path"]))
        params.setdefault("action_names", ctx.extras.get("action_names"))
        return cls(**params)

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    def reset(self) -> None:
        self._runtime.reset()

    def _state(self, obs: Observation) -> np.ndarray:
        parts = [np.asarray(obs.joint(k).position_rad) for k in self._state_keys]
        for k in self._feature_keys:
            if k not in obs.features:
                raise ValidationError(f"观测缺少特征 {k!r}")
            parts.append(np.asarray(obs.features[k]))
        return np.concatenate(parts).astype(np.float64)

    def act(self, obs: Observation) -> ActionChunk:
        images = []
        for name in self._image_names:
            if name not in obs.images:
                raise ValidationError(f"观测缺少相机 {name!r}")
            images.append(np.ascontiguousarray(obs.images[name].color, dtype=np.uint8))
        out = (
            self._runtime.infer(self._state(obs), images)
            if images
            else self._runtime.infer(self._state(obs))
        )
        arr = np.asarray(out, dtype=np.float64).reshape(self._spec.horizon, -1)
        return ActionChunk(obs.stamp_s, self._spec.dt_s, arr, self._spec.action_names)
