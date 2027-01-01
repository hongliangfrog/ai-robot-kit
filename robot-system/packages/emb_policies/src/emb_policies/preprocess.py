"""图像预处理参考实现（与 C++ `emb::runtime::ImagePreprocess` 逐项一致，tests/golden/image.json）。

HWC uint8 RGB → CHW float32：
1. 双线性缩放，半像素中心对齐（align_corners=False，与 PyTorch `F.interpolate(mode="bilinear")` 一致）；
2. 除以 255；
3. 按通道 (x - mean) / std。

部署时前后处理不一致是出错最常见的原因（方案 8.0.13），所以训练导出、Python 推理、C++ 推理共用这一份定义。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, ValidationError


def resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """(h, w, c) → (out_h, out_w, c) float32，半像素中心、边界钳位。"""
    a = np.asarray(img, dtype=np.float32)
    if a.ndim != 3:
        raise ValidationError(f"图像形状应为 (H, W, C)，实际 {a.shape}")
    h, w = a.shape[:2]
    sy, sx = h / out_h, w / out_w
    ys = np.clip((np.arange(out_h) + 0.5) * sy - 0.5, 0.0, h - 1)
    xs = np.clip((np.arange(out_w) + 0.5) * sx - 0.5, 0.0, w - 1)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0).astype(np.float32)[:, None, None]
    wx = (xs - x0).astype(np.float32)[None, :, None]
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return np.asarray(top * (1 - wy) + bot * wy, dtype=np.float32)


@dataclass(frozen=True)
class ImagePreprocess:
    out_h: int = 224
    out_w: int = 224
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if self.out_h < 1 or self.out_w < 1:
            raise ConfigError("输出尺寸必须为正")
        if any(s <= 0 for s in self.std):
            raise ConfigError("std 必须为正")

    def apply(self, img: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 → (3, out_h, out_w) float32。"""
        x = resize_bilinear(img, self.out_h, self.out_w) / np.float32(255.0)
        x = (x - np.asarray(self.mean, dtype=np.float32)) / np.asarray(self.std, dtype=np.float32)
        return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_h": self.out_h,
            "out_w": self.out_w,
            "mean": list(self.mean),
            "std": list(self.std),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> ImagePreprocess:
        def triple(key: str, default: Sequence[float]) -> tuple[float, float, float]:
            v = [float(x) for x in d.get(key, default)]
            if len(v) != 3:
                raise ConfigError(f"{key} 应为 3 个数")
            return (v[0], v[1], v[2])

        return ImagePreprocess(
            int(d.get("out_h", 224)),
            int(d.get("out_w", 224)),
            triple("mean", (0, 0, 0)),
            triple("std", (1, 1, 1)),
        )
