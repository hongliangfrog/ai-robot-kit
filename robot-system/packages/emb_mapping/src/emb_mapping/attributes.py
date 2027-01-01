"""类别无关的物体属性描述（ADR-0023）：颜色名、大小档、形状——让"没注册过的东西"也能被说出来、被指代。

开放词汇感知的两层：
1. **几何 + 外观属性**（本模块，零依赖、确定性、真机可用）：任何分割出来的物体都能得到"红色 / 小 / 方"这类描述，
   用户说"那个红的""小的蓝色东西"时可以直接匹配，不需要事先注册；
2. **语义类别**（`open_vocab.py`）：注册原型库给出已知类别；可选的视觉语言模型给出任意类别名（"遥控器""马克杯"）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emb_mapping.rgbd_detector import rgb_to_hsv

# 色相区间（H ∈ [0, 1)）→ 颜色名；红色跨 0 点
_HUES: tuple[tuple[float, float, str], ...] = (
    (0.000, 0.040, "red"),
    (0.040, 0.105, "orange"),
    (0.105, 0.190, "yellow"),
    (0.190, 0.450, "green"),
    (0.450, 0.530, "cyan"),
    (0.530, 0.720, "blue"),
    (0.720, 0.830, "purple"),
    (0.830, 0.940, "pink"),
    (0.940, 1.001, "red"),
)

COLOR_ZH = {
    "red": "红色",
    "orange": "橙色",
    "yellow": "黄色",
    "green": "绿色",
    "cyan": "青色",
    "blue": "蓝色",
    "purple": "紫色",
    "pink": "粉色",
    "white": "白色",
    "gray": "灰色",
    "black": "黑色",
    "brown": "棕色",
}
SIZE_ZH = {"small": "小", "medium": "中等", "large": "大"}
SHAPE_ZH = {"box": "方形", "round": "圆形", "tall": "高的", "flat": "扁平", "open": "开口"}


@dataclass(frozen=True)
class ObjectAttributes:
    color: str  # 英文规范名（red / blue / ...）
    size: str  # small / medium / large
    shape: str  # box / round / tall / flat / open
    dims_m: tuple[float, float, float]  # 水平长边、水平短边、高
    volume_m3: float

    def describe_zh(self, category: str = "") -> str:
        noun = category or "东西"
        return f"{SIZE_ZH[self.size]}的{COLOR_ZH.get(self.color, self.color)}{noun}"

    def to_dict(self) -> dict[str, object]:
        return {
            "color": self.color,
            "size": self.size,
            "shape": self.shape,
            "dims_m": [round(v, 3) for v in self.dims_m],
            "volume_m3": round(self.volume_m3, 6),
        }


def dominant_color(rgb_pixels: np.ndarray) -> str:
    """物体像素（N×3 uint8）的主色名。低饱和度按亮度分白 / 灰 / 黑；暗橙色归为棕色。"""
    px = np.asarray(rgb_pixels).reshape(-1, 3)
    if px.size == 0:
        return "gray"
    hsv = rgb_to_hsv(px)
    s, v = hsv[:, 1], hsv[:, 2]
    colorful = (s > 0.25) & (v > 0.15)
    if colorful.mean() < 0.3:
        vm = float(np.median(v))
        return "white" if vm > 0.75 else "black" if vm < 0.25 else "gray"
    h = hsv[colorful, 0]
    # 色相是环形量：用单位圆均值求主色相
    ang = 2 * np.pi * h
    mean = float(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi)) % 1.0
    name = next(n for lo, hi, n in _HUES if lo <= mean < hi)
    if name == "orange" and float(np.median(v[colorful])) < 0.55:
        return "brown"
    return name


def size_class(dims_m: tuple[float, float, float]) -> str:
    m = max(dims_m)
    return "small" if m < 0.045 else "medium" if m < 0.12 else "large"


def shape_class(dims_m: tuple[float, float, float], fill: float) -> str:
    """由 3D 尺寸与图像填充率粗分形状。开口容器（碗）在俯视深度上填充率低、高度小。"""
    long_, short, h = dims_m
    horiz = max(long_, 1e-3)
    if h > 1.6 * horiz:
        return "tall"
    if h < 0.45 * horiz and fill < 0.75:
        return "open"
    if h < 0.35 * horiz:
        return "flat"
    return "box" if fill > 0.85 and short / horiz > 0.6 else "round"


def describe(
    rgb_pixels: np.ndarray, dims_m: tuple[float, float, float], fill: float
) -> ObjectAttributes:
    d = (float(dims_m[0]), float(dims_m[1]), float(dims_m[2]))
    return ObjectAttributes(
        dominant_color(rgb_pixels),
        size_class(d),
        shape_class(d, fill),
        d,
        max(d[0] * d[1] * d[2], 0.0),
    )
