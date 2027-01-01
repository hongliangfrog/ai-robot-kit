"""均值-方差归一化（与 C++ `Normalizer` 一致，见 tests/golden/normalizer.json）。

    x_norm = (x - mean) / max(std, eps)
    x      = x_norm * max(std, eps) + mean

部署时策略的前后处理必须与训练完全一致，这是部署出错最常见的原因（方案 8.0.13）。
统计量从训练产物中读取，Python 与 C++ 共用同一份 JSON。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.types import FloatArray, as_vector


class Normalizer:
    """按维度的均值-方差归一化。"""

    def __init__(
        self,
        mean: Sequence[float] | FloatArray,
        std: Sequence[float] | FloatArray,
        eps: float = 1e-8,
    ) -> None:
        self.mean: FloatArray = as_vector(mean, "mean")
        self.std: FloatArray = as_vector(std, "std", self.mean.shape[0])
        if eps <= 0:
            raise ValidationError("eps 必须为正")
        self.eps = float(eps)
        self._scale = np.maximum(self.std, self.eps)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    def normalize(self, x: Any) -> FloatArray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape[-1] != self.dim:
            raise ValidationError(f"维度应为 {self.dim}，实际 {arr.shape[-1]}")
        return (arr - self.mean) / self._scale

    def denormalize(self, x: Any) -> FloatArray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape[-1] != self.dim:
            raise ValidationError(f"维度应为 {self.dim}，实际 {arr.shape[-1]}")
        return arr * self._scale + self.mean

    @staticmethod
    def fit(data: Any, eps: float = 1e-8) -> Normalizer:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValidationError("fit 需要 (N, D) 数据")
        return Normalizer(arr.mean(axis=0), arr.std(axis=0), eps)

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "eps": self.eps}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Normalizer:
        try:
            return Normalizer(d["mean"], d["std"], float(d.get("eps", 1e-8)))
        except KeyError as exc:
            raise ConfigError(f"归一化参数缺少字段：{exc}") from exc

    @staticmethod
    def load(path: str | Path) -> Normalizer:
        p = Path(path)
        if not p.is_file():
            raise ConfigError(f"归一化参数文件不存在：{p}")
        return Normalizer.from_dict(json.loads(p.read_text(encoding="utf-8")))
