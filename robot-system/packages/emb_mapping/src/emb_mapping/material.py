"""材质与可抓性评估（能力盘点 §不具备 3：透明 / 反光 / 柔软 / 过重的物体）。

以前的做法是"看见了就抓"；透明杯子深度缺失、反光物体深度跳变、软物体抓了会变形，结果是空抓或把东西碰倒。
顶级系统先判断**能不能抓、该怎么抓**，不能抓就明确告诉用户（而不是失败三次再报错）。

从 RGB-D 掩码区域计算几个稳健的统计量（纯 numpy，真机同样可用）：

- `depth_valid_ratio`：掩码内有效深度像素比例。透明物体（玻璃杯、塑料瓶）通常 < 0.6；
- `depth_roughness_m`：有效深度的局部离散度（相邻像素差的中位数）。反光 / 镜面物体深度噪声大；
- `specular_ratio`：高亮近白（饱和度低、亮度高）像素比例；
- `edge_depth_gap`：掩码边缘内外深度差——透明物体"看穿"到桌面，内外深度几乎相同。

输出 `MaterialAssessment`：`kind`（opaque / transparent / reflective / deformable_suspect）、
`graspable`（bool）、`reason`（错误码可识别的短语）、`strategy`（给操作层的建议：`normal` / `slow_close` /
`side_grasp` / `refuse`）。

负载：`PayloadEstimator` 按抓起后腕 / 肩关节力矩的增量估计质量（SO-101 位置环也返回 present_load），
超过 `max_payload_kg` → 放下并报告"太重"。没有力矩数据时按体积 × 保守密度估算上限。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MaterialConfig:
    transparent_valid_max: float = 0.6  # 有效深度比例低于它 → 疑似透明
    transparent_gap_max_m: float = 0.012  # 边缘内外深度差小于它（看穿到桌面）→ 加强透明判定
    reflective_rough_min_m: float = 0.008  # 深度粗糙度大于它 → 疑似反光
    specular_min: float = 0.12  # 高光像素比例大于它 → 疑似反光
    min_pixels: int = 30
    # 可接受的物体尺寸（夹爪行程与安全）
    max_width_m: float = 0.085
    min_width_m: float = 0.012


@dataclass(frozen=True)
class MaterialAssessment:
    kind: str
    graspable: bool
    strategy: str
    reason: str
    depth_valid_ratio: float
    depth_roughness_m: float
    specular_ratio: float
    edge_depth_gap_m: float

    def to_dict(self) -> dict[str, object]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return out


def assess(
    color: np.ndarray,
    depth_m: np.ndarray | None,
    mask: np.ndarray,
    width_m: float | None = None,
    config: MaterialConfig | None = None,
) -> MaterialAssessment:
    """单帧评估。`width_m` 为物体水平短边（来自属性），用于夹爪行程检查。"""
    c = config or MaterialConfig()
    m = np.asarray(mask, dtype=bool)
    n = int(m.sum())
    rgb = np.asarray(color, dtype=np.float32)[m] / 255.0 if n else np.zeros((0, 3), np.float32)
    mx = rgb.max(axis=1) if n else np.zeros(0)
    mn = rgb.min(axis=1) if n else np.zeros(0)
    spec = float(np.mean((mx > 0.92) & ((mx - mn) < 0.08))) if n else 0.0
    valid_ratio, rough, gap = 1.0, 0.0, 1.0
    if depth_m is not None and n >= c.min_pixels:
        d = np.asarray(depth_m, dtype=np.float32)
        dv = d[m]
        ok = np.isfinite(dv) & (dv > 0)
        valid_ratio = float(ok.mean())
        # 粗糙度：掩码内水平相邻两像素都有效时的深度差中位数
        both = m[:, 1:] & m[:, :-1] & (d[:, 1:] > 0) & (d[:, :-1] > 0)
        diffs = np.abs(d[:, 1:] - d[:, :-1])[both]
        rough = float(np.median(diffs)) if diffs.size else 0.0
        ring = _dilate(m, 3) & ~m & (d > 0)
        if ring.any() and ok.any():
            gap = float(abs(np.median(d[ring]) - np.median(dv[ok])))
    kind, strategy, reason = "opaque", "normal", ""
    if n < c.min_pixels:
        kind, strategy, reason = "unknown", "refuse", "too_small_to_assess"
    elif valid_ratio < c.transparent_valid_max or (
        valid_ratio < 0.85 and gap < c.transparent_gap_max_m
    ):
        kind, strategy, reason = "transparent", "refuse", "material_transparent"
    elif rough > c.reflective_rough_min_m or spec > c.specular_min:
        kind, strategy, reason = "reflective", "slow_close", ""
    if width_m is not None and kind != "transparent":
        if width_m > c.max_width_m:
            strategy, reason = "refuse", "too_wide_for_gripper"
        elif width_m < c.min_width_m:
            strategy, reason = "refuse", "too_thin_for_gripper"
    return MaterialAssessment(
        kind, strategy != "refuse", strategy, reason, valid_ratio, rough, spec, gap
    )


def fuse(assessments: Sequence[MaterialAssessment]) -> MaterialAssessment | None:
    """多帧融合：透明需要多数帧同意（单帧深度缺失可能是遮挡）；拒绝原因取最常见的。"""
    if not assessments:
        return None
    kinds = [a.kind for a in assessments]
    kind = max(set(kinds), key=kinds.count)
    pick = [a for a in assessments if a.kind == kind]
    refuse = [a for a in pick if not a.graspable]
    best = (
        refuse[0]
        if len(refuse) * 2 > len(pick)
        else next((a for a in pick if a.graspable), pick[0])
    )
    return best


@dataclass(frozen=True)
class PayloadConfig:
    max_payload_kg: float = 0.25  # SO-101 保守上限（真机标定后修改）
    nm_per_kg: float = 0.9  # 肩关节力矩增量 / 质量（按臂长标定；默认 ≈ 9.8 × 0.09 m）
    density_upper_kg_m3: float = 1200.0  # 没有力矩数据时的保守密度上限


class PayloadEstimator:
    """抓起前后关节力矩增量 → 质量估计。"""

    def __init__(self, config: PayloadConfig | None = None) -> None:
        self.config = config or PayloadConfig()

    def from_effort(
        self, before_nm: Sequence[float], after_nm: Sequence[float], joint_index: int = 1
    ) -> float:
        b = np.asarray(before_nm, float)
        a = np.asarray(after_nm, float)
        return max(0.0, abs(float(a[joint_index] - b[joint_index])) / self.config.nm_per_kg)

    def from_volume(self, dims_m: Sequence[float]) -> float:
        d = np.asarray(dims_m, float)
        return float(np.prod(d)) * self.config.density_upper_kg_m3

    def too_heavy(self, kg: float) -> bool:
        return kg > self.config.max_payload_kg
