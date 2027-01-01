"""激光有效性判定（迭代 v27）：碰撞监控与 SSM 共用，避免两处各写一遍。

"没有回波"不能当成"前方空旷"（激光停转 / 被遮挡 / 驱动吐全 inf）。一圈扫描里有效点（有限且 > 2 cm）比例
低于 `min_ratio` 记为一帧"无效"；连续 `frames` 帧无效才判失效，失效后连续 `frames` 帧有效才恢复（迟滞）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def valid_ratio(ranges: np.ndarray) -> float:
    r = np.asarray(ranges, float)
    if r.size == 0:
        return 0.0
    return float(np.mean(np.isfinite(r) & (r > 0.02)))


@dataclass
class ValidityLatch:
    min_ratio: float = 0.0  # 0 = 不检查（始终有效）
    frames: int = 3
    failed: bool = False
    _bad: int = 0
    _good: int = 0

    def update(self, ranges: np.ndarray) -> bool:
        """喂一帧扫描，返回当前是否判为**失效**。"""
        if self.min_ratio <= 0:
            return False
        n = max(1, int(self.frames))
        if valid_ratio(ranges) < self.min_ratio:
            self._bad += 1
            self._good = 0
            if self._bad >= n:
                self.failed = True
        else:
            self._good += 1
            self._bad = 0
            if self.failed and self._good >= n:
                self.failed = False
        return self.failed
