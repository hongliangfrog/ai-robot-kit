"""开放词汇物体感知（ADR-0023）：先分割出"所有东西"，再给每个东西贴上类别与属性。

产业界做法（OK-Robot、ConceptGraphs、DovSG、HOV-SG）是"类别无关分割 + 开放词汇打标签 + 3D 融合"：
检测不再局限于训练过的类别，任何能被分割出来的物体都进入世界模型，语言在世界模型上做指代匹配。

本模块把这条流水线落到仓库现有接口上：

    RGB-D 帧 ──类别无关分割（支撑面 + 深度连通域，`RgbdObjectDetector.candidates`）──▶ 候选物体
          └─▶ 属性（颜色 / 大小 / 形状，`attributes.describe`）
          └─▶ 类别：① 注册原型库最近邻（已知物体，分数高时采纳）
                    ② 可选 `RegionLabeler`（视觉语言模型 / 开放词汇检测器，例如 SAM 3、OWLv2、Qwen-VL 的本地部署）
                    ③ 都没有 → "object"（仍可被属性指代："那个红的"）
          ──▶ `OpenVocabDetection`（`Detection` 子类：label + 属性 + 掩码 + 候选类别分数）

`RegionLabeler` 是协议：输入裁剪图与候选词表，输出（类别，分数）。仓库不下载任何模型；
接入真实模型只需实现 `label(crop_rgb, vocabulary) -> list[(name, score)]`，并在配置 `perception.labeler` 中注册。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from emb_core.interfaces import Detection
from emb_core.types import CameraFrame
from emb_mapping.attributes import ObjectAttributes, describe
from emb_mapping.rgbd_detector import ObjectCatalog, RgbdObjectDetector

GENERIC = "object"


@runtime_checkable
class RegionLabeler(Protocol):
    """开放词汇打标签器：裁剪的 RGB 图（H×W×3 uint8）+ 候选词表 → [(类别, 分数)]，分数高的在前。"""

    def label(self, crop_rgb: np.ndarray, vocabulary: Sequence[str]) -> list[tuple[str, float]]: ...


@dataclass(frozen=True, eq=False)
class OpenVocabDetection(Detection):
    attributes: ObjectAttributes | None = field(default=None, compare=False)
    candidates: tuple[tuple[str, float], ...] = field(default=(), compare=False)
    source: str = "catalog"  # catalog / labeler / generic


@dataclass(frozen=True)
class OpenVocabConfig:
    catalog_min_score: float = 0.35  # 原型库分数达到才采纳为已知类别
    labeler_min_score: float = 0.25
    crop_pad_px: int = 4


class OpenVocabDetector:
    """实现 `Detector` 接口（`detect(frame) -> list[Detection]`），输出 `OpenVocabDetection`。"""

    def __init__(
        self,
        segmenter: RgbdObjectDetector,
        catalog: ObjectCatalog | None = None,
        labeler: RegionLabeler | None = None,
        vocabulary: Sequence[str] = (),
        config: OpenVocabConfig | None = None,
        color_correction: Any = None,
    ) -> None:
        # 颜色标定（color_calibration.ColorCorrection）：只用于颜色命名，不影响分割
        self.color_correction = color_correction
        self.segmenter = segmenter
        self.catalog = catalog if catalog is not None else segmenter.catalog
        self.labeler = labeler
        self.vocabulary = tuple(vocabulary)
        self.config = config or OpenVocabConfig()
        self.camera_pose = segmenter.camera_pose

    def _crop(self, frame: CameraFrame, box: tuple[float, float, float, float]) -> np.ndarray:
        img = np.asarray(frame.color)
        p = self.config.crop_pad_px
        x0, y0, x1, y1 = (int(v) for v in box)
        return img[
            max(0, y0 - p) : min(img.shape[0], y1 + p), max(0, x0 - p) : min(img.shape[1], x1 + p)
        ]

    def detect(self, frame: CameraFrame) -> list[Detection]:
        c = self.config
        out: list[Detection] = []
        for f, mask, box in self.segmenter.candidates(frame):
            sz = [float(v) for v in f.size_m]
            px = np.asarray(frame.color)[mask]
            if self.color_correction is not None:
                px = self.color_correction.apply(px)
            attrs = describe(px, (sz[0], sz[1], sz[2]), f.fill)
            label, score, source = GENERIC, 0.0, "generic"
            cands: list[tuple[str, float]] = []
            if self.catalog is not None and self.catalog.prototypes:
                known, s = self.catalog.classify(f)
                if known != "unknown":
                    cands.append((known, float(s)))
                if known != "unknown" and s >= c.catalog_min_score:
                    label, score, source = known, float(s), "catalog"
            if source == "generic" and self.labeler is not None and self.vocabulary:
                ranked = self.labeler.label(self._crop(frame, box), self.vocabulary)
                cands += [(str(n), float(s)) for n, s in ranked[:5]]
                if ranked and ranked[0][1] >= c.labeler_min_score:
                    label, score, source = str(ranked[0][0]), float(ranked[0][1]), "labeler"
            if source == "generic":
                score = 0.5  # 物体本身是可信的（几何分割），只是不知道叫什么
            out.append(
                OpenVocabDetection(
                    label,
                    score,
                    box,
                    mask=mask,
                    attributes=attrs,
                    candidates=tuple(cands),
                    source=source,
                )
            )
        return out


class KeywordLabeler:
    """确定性的"打标签器"替身（测试 / 无模型时的演示）：按颜色 + 形状映射到词表中的类别。

    真机上应换成视觉语言模型；这里只用于验证整条开放词汇流水线（替换打标签器不需要改其他代码）。
    """

    def __init__(self, rules: Sequence[tuple[str, str, str]]) -> None:
        # (color, shape, category)，"*" 通配
        self.rules = tuple(rules)

    def label(self, crop_rgb: np.ndarray, vocabulary: Sequence[str]) -> list[tuple[str, float]]:
        from emb_mapping.attributes import dominant_color

        color = dominant_color(np.asarray(crop_rgb).reshape(-1, 3))
        hits = [cat for c, _s, cat in self.rules if c in ("*", color) and cat in vocabulary]
        return [(h, 0.6) for h in hits[:1]]


def make_labeler(spec: Any) -> RegionLabeler | None:
    """按配置创建打标签器：None / {type: keyword, rules: [[color, shape, category], ...]}。

    视觉语言模型打标签器（需要下载模型 / 访问服务）由部署方实现 `RegionLabeler` 后在这里注册。
    """
    if not spec:
        return None
    kind = str(spec.get("type", ""))
    if kind == "keyword":
        return KeywordLabeler([(str(r[0]), str(r[1]), str(r[2])) for r in spec.get("rules", [])])
    from emb_mapping.vlm_labeler import CachingLabeler, HttpDetectorLabeler, VlmChatLabeler

    inner: Any = None
    if kind == "vlm_chat":
        inner = VlmChatLabeler(
            str(spec["url"]),
            str(spec.get("model", "qwen2.5-vl-7b-instruct")),
            str(spec.get("api_key_env", "EMB_VLM_API_KEY")),
            float(spec.get("timeout_s", 3.0)),
        )
    elif kind == "http_detector":
        inner = HttpDetectorLabeler(str(spec["url"]), float(spec.get("timeout_s", 2.0)))
    if inner is not None:
        return CachingLabeler(inner, int(spec.get("cache", 256)))
    from emb_core.errors import ConfigError

    raise ConfigError(
        f"未知的 perception.labeler 类型 {kind!r}（可选：keyword / vlm_chat / http_detector）"
    )
