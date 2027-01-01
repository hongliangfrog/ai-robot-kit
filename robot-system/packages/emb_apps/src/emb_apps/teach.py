"""教它认识新东西（产品待办 P16）：用户在控制台点"教它认识"，把物体放在机器人面前的桌上，输入名字。

以前注册物体要工程师跑 `tools/register_objects.py`。现在：
1. `TeachSession.start(name)`：记下名字，要求机器人站在某张台面前；
2. `capture()`（控制台按钮，拍 3 ~ 5 次，每次让用户转一下物体）：对当前帧做类别无关分割，
   取**离台面中心最近、且只有一个候选**的物体的特征（颜色直方图、尺寸、填充率）；有多个候选时让用户先清理桌面；
3. `finish()`：样本 ≥ `min_samples` → 更新原型库（`ObjectCatalog.fit` 增量：已有类别合并样本），保存 YAML；
   同时把名字加进词表（说法 → 规范名），之后"把 <名字> 拿过来"就能用；
4. 质量检查：同一名字的样本特征离散度过大（拍到了不同东西）→ 拒绝并提示重拍；与已有类别太像 → 警告"和杯子很像"。

感知模块由调用方注入（`segment(frame) -> [(features, mask, box)]`，即 `RgbdObjectDetector.candidates`）。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TeachConfig:
    min_samples: int = 3
    max_samples: int = 8
    max_spread: float = 0.35  # 样本到样本均值的平均原型距离上限
    similar_warn: float = 0.25  # 与已有类别原型距离小于它 → 警告


@dataclass
class TeachSession:
    catalog: Any  # emb_mapping.rgbd_detector.ObjectCatalog
    segment: Callable[[Any], Sequence[tuple[Any, Any, Any]]]
    config: TeachConfig = field(default_factory=TeachConfig)
    name: str = ""
    samples: list[Any] = field(default_factory=list)
    center_px: tuple[float, float] | None = None

    def start(self, name: str) -> None:
        n = name.strip()
        if not n or len(n) > 20 or not re.fullmatch(r"[\w\u4e00-\u9fff\- ]+", n):
            raise ValueError("名字 1 ~ 20 个字，只能是中英文、数字、空格、- 和 _")
        self.name = n
        self.samples = []

    def capture(self, frame: Any) -> tuple[bool, str]:
        if not self.name:
            return False, "先输入名字"
        if len(self.samples) >= self.config.max_samples:
            return False, "已经拍够了，点“完成”"
        cands = list(self.segment(frame))
        if not cands:
            return False, "没看到东西：把它放在机器人正前方的桌面上"
        if len(cands) > 1:
            # 只保留离图像中心最近的；其他离得很远就忽略，否则要求清理
            h, w = np.asarray(frame.color).shape[:2]
            cx, cy = (w / 2, h / 2) if self.center_px is None else self.center_px
            dist = sorted(
                (((b[0] + b[2]) / 2 - cx) ** 2 + ((b[1] + b[3]) / 2 - cy) ** 2, i)
                for i, (_, _, b) in enumerate(cands)
            )
            if dist[1][0] < 4 * dist[0][0] + 1600:
                return False, "桌上东西太多：只留下要教的那一个"
            cands = [cands[dist[0][1]]]
        self.samples.append(cands[0][0])
        return (
            True,
            f"拍好了 {len(self.samples)} 张，转一下再拍（至少 {self.config.min_samples} 张）",
        )

    def _spread(self) -> float:
        from emb_mapping.rgbd_detector import Prototype

        hist = np.mean([f.hist for f in self.samples], axis=0)
        size = np.mean([f.size_m for f in self.samples], axis=0)
        proto = Prototype(
            self.name,
            hist,
            size,
            float(np.mean([f.height_m for f in self.samples])),
            float(np.mean([f.fill for f in self.samples])),
            len(self.samples),
        )
        return float(np.mean([self.catalog.distance(f, proto) for f in self.samples]))

    def finish(self, save_path: str | Path | None = None) -> tuple[bool, str]:
        c = self.config
        if len(self.samples) < c.min_samples:
            return False, f"至少拍 {c.min_samples} 张（现在 {len(self.samples)} 张）"
        spread = self._spread()
        if spread > c.max_spread:
            self.samples = []
            return False, "几张照片不像同一个东西，请重新拍（每次只放这一个）"
        warn = ""
        for p in self.catalog.prototypes:
            if p.label == self.name:
                continue
            if np.mean([self.catalog.distance(f, p) for f in self.samples]) < c.similar_warn:
                warn = f"（提示：它和“{p.label}”长得很像，说的时候最好加上颜色或位置）"
        # 增量更新：保留其他类别原型；同名类别合并旧样本数（加权）
        old = {p.label: p for p in self.catalog.prototypes}
        from emb_mapping.rgbd_detector import Prototype

        n_new = len(self.samples)
        hist = np.mean([f.hist for f in self.samples], axis=0)
        size = np.mean([f.size_m for f in self.samples], axis=0)
        h = float(np.mean([f.height_m for f in self.samples]))
        fill = float(np.mean([f.fill for f in self.samples]))
        if self.name in old:
            o = old[self.name]
            w0 = o.n / (o.n + n_new)
            hist, size = w0 * o.hist + (1 - w0) * hist, w0 * o.size_m + (1 - w0) * size
            h, fill = w0 * o.height_m + (1 - w0) * h, w0 * o.fill + (1 - w0) * fill
            n_new += o.n
        old[self.name] = Prototype(self.name, hist, size, h, fill, n_new)
        self.catalog.prototypes = list(old.values())
        if save_path is not None:
            import yaml

            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                yaml.safe_dump(self.catalog.to_dict(), allow_unicode=True, sort_keys=False), "utf-8"
            )
        name, self.name, self.samples = self.name, "", []
        return True, f"记住了“{name}”{warn}"


def add_to_vocabulary(
    vocab_categories: dict[str, str], name: str, aliases: Sequence[str] = ()
) -> None:
    """新类别：名字本身即规范名；别名指向它。"""
    vocab_categories[name] = name
    for a in aliases:
        if a.strip():
            vocab_categories[a.strip()] = name
