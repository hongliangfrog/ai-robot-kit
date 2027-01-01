"""颜色自动标定（路线图 A3）：让颜色属性（"红的""黄色的"）在真实灯光下也可靠。

真实环境的暖光 / 冷光 / 暗光会让相机看到的颜色整体偏移：暖光下白色偏黄、黄色偏橙，
固定阈值的颜色命名（`attributes.dominant_color`）就会判错，用户说"黄色的方块"时找不到。

方法（相机 ISP 与摄影后期通用的做法，确定性、零依赖）：
1. 在场所里放一个**已知颜色的参考物**（白色 / 灰色卡片最好；也可用几个已知颜色的物体），拍一帧；
2. 用参考像素的均值与参考色真值，按最小二乘拟合**对角增益**（白平衡，von Kries 模型）；
   参考色有 3 种以上且不共线时，拟合 **3×3 色彩校正矩阵**（CCM）；
3. 校正结果写入感知配置 `perception.color_correction`；属性识别前先校正像素。

只校正用于"命名颜色"的像素，不改检测与深度。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from emb_core.errors import ValidationError


@dataclass(frozen=True)
class ColorCorrection:
    """RGB 线性校正：`out = clip(M @ rgb)`，rgb ∈ [0, 1]。对角矩阵即白平衡增益。"""

    matrix: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )

    @property
    def M(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=np.float64)

    @property
    def is_identity(self) -> bool:
        return bool(np.allclose(self.M, np.eye(3)))

    def apply(self, rgb_u8: np.ndarray) -> np.ndarray:
        """uint8 RGB (..., 3) → 校正后的 uint8 RGB。"""
        if self.is_identity:
            out: np.ndarray = np.asarray(rgb_u8)
            return out
        x = np.asarray(rgb_u8, dtype=np.float64).reshape(-1, 3) / 255.0
        y = np.clip(x @ self.M.T, 0.0, 1.0)
        res: np.ndarray = (y * 255.0 + 0.5).astype(np.uint8).reshape(np.asarray(rgb_u8).shape)
        return res

    def to_dict(self) -> dict[str, Any]:
        return {"matrix": [[round(float(v), 5) for v in row] for row in self.M]}

    @staticmethod
    def from_dict(d: Mapping[str, Any] | None) -> ColorCorrection:
        if not d:
            return ColorCorrection()
        m = np.asarray(d.get("matrix", np.eye(3)), dtype=np.float64)
        if m.shape != (3, 3) or not np.all(np.isfinite(m)):
            raise ValidationError("color_correction.matrix 应为 3×3 有限数")
        return ColorCorrection(_rows(m))


Row3 = tuple[float, float, float]


def _rows(m: np.ndarray) -> tuple[Row3, Row3, Row3]:
    a = np.asarray(m, dtype=np.float64).reshape(3, 3)
    r: list[Row3] = [(float(a[i, 0]), float(a[i, 1]), float(a[i, 2])) for i in range(3)]
    return (r[0], r[1], r[2])


def _robust_mean(px: np.ndarray) -> np.ndarray:
    """参考区域像素的稳健均值（去掉过曝与最暗 10%）。"""
    x = np.asarray(px, dtype=np.float64).reshape(-1, 3) / 255.0
    lum = x.mean(axis=1)
    keep = (lum > np.percentile(lum, 10)) & (x.max(axis=1) < 0.98)
    x = x[keep] if keep.sum() >= 10 else x
    return np.median(x, axis=0)


def fit_white_balance(
    reference_pixels: np.ndarray, reference_rgb: Sequence[float] = (0.8, 0.8, 0.8)
) -> ColorCorrection:
    """单个中性色参考（白 / 灰卡）→ 对角增益。`reference_rgb` 为参考物在标准光下的颜色（0 ~ 1）。"""
    seen = _robust_mean(reference_pixels)
    if np.any(seen < 0.03):
        raise ValidationError(
            f"参考区域太暗（{np.round(seen, 3).tolist()}），请补光或换更亮的参考物"
        )
    gains = np.asarray(reference_rgb, dtype=np.float64) / seen
    if np.any(gains > 4.0) or np.any(gains < 0.25):
        raise ValidationError(
            f"白平衡增益 {np.round(gains, 2).tolist()} 超出合理范围：参考物可能选错了"
        )
    return ColorCorrection(_rows(np.diag(gains)))


def fit_color_matrix(
    samples: Sequence[tuple[np.ndarray, Sequence[float]]], ridge: float = 1e-3
) -> ColorCorrection:
    """多个参考色 [(像素, 真值 rgb)] → 3×3 色彩校正矩阵（带岭回归，参考色少时退化为接近白平衡）。"""
    if len(samples) < 3:
        if len(samples) == 1:
            return fit_white_balance(samples[0][0], samples[0][1])
        raise ValidationError("色彩校正矩阵至少需要 3 个参考色（或 1 个中性色做白平衡）")
    X = np.stack([_robust_mean(px) for px, _ in samples])  # 观测 N×3
    Y = np.asarray([list(t) for _, t in samples], dtype=np.float64)  # 真值 N×3
    # 最小化 ||X Mᵀ - Y||² + ridge ||M - I||²
    A = X.T @ X + ridge * np.eye(3)
    B = X.T @ Y + ridge * np.eye(3)
    M = np.linalg.solve(A, B).T
    return ColorCorrection(_rows(M))


def evaluate(corr: ColorCorrection, samples: Sequence[tuple[np.ndarray, str]]) -> float:
    """校正后颜色命名准确率：[(像素, 期望颜色名)]。"""
    from emb_mapping.attributes import dominant_color

    if not samples:
        return 1.0
    ok = sum(dominant_color(corr.apply(px)) == name for px, name in samples)
    return ok / len(samples)
