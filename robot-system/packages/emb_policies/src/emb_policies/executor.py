"""动作块执行器：策略以低频输出动作块，执行器在控制频率下给出每个时刻的目标。

两种模式（C++ `ChunkExecutor` 与此一致，见 tests/golden/executor.json）：

- `latest`：只用最新的动作块，在相邻动作之间线性插值。
- `ensemble`：时间集成（ACT 论文的 temporal ensembling）。对所有覆盖当前时刻的动作块
  各自插值得到候选值，按权重 w_i = exp(-k * i) 加权平均，i = 0 对应最旧的块
  （与 ACT 原文一致：k 越大越偏向较早的预测，动作越平滑；k = 0 为等权平均）。

超出范围的处理：
- t 早于块的起点：取第一个动作；
- t 晚于块的终点：取最后一个动作（保持），同时 `stale` 为 True，调用方可据此报警或停止。
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from emb_core.errors import ValidationError
from emb_core.types import ActionChunk, FloatArray


def interpolate(chunk: ActionChunk, t_s: float) -> FloatArray:
    """在动作块内线性插值；超出范围时取端点。"""
    pos = chunk.positions_rad
    if chunk.horizon == 1:
        return np.array(pos[0])
    u = (t_s - chunk.stamp_s) / chunk.dt_s
    if u <= 0.0:
        return np.array(pos[0])
    last = chunk.horizon - 1
    if u >= last:
        return np.array(pos[last])
    i = math.floor(u)
    frac = u - i
    return np.asarray((1.0 - frac) * pos[i] + frac * pos[i + 1], dtype=np.float64)


class ChunkExecutor:
    """把动作块序列转换为控制频率下的目标位置。"""

    def __init__(self, mode: str = "latest", ensemble_k: float = 0.01, max_chunks: int = 8) -> None:
        if mode not in ("latest", "ensemble"):
            raise ValidationError(f"mode 只能是 latest 或 ensemble：{mode}")
        if max_chunks < 1:
            raise ValidationError("max_chunks 至少为 1")
        self.mode = mode
        self.ensemble_k = float(ensemble_k)
        self._chunks: deque[ActionChunk] = deque(maxlen=max_chunks if mode == "ensemble" else 1)
        self._names: tuple[str, ...] | None = None

    def reset(self) -> None:
        self._chunks.clear()
        self._names = None

    @property
    def has_action(self) -> bool:
        return bool(self._chunks)

    def push(self, chunk: ActionChunk) -> None:
        if self._names is not None and chunk.names != self._names:
            raise ValidationError(f"动作维度名称变化：{self._names} -> {chunk.names}")
        if self._chunks and chunk.stamp_s < self._chunks[-1].stamp_s:
            raise ValidationError("动作块时间戳倒退")
        self._names = chunk.names
        self._chunks.append(chunk)

    def is_stale(self, t_s: float) -> bool:
        """当前时刻是否已超出最新动作块的终点。"""
        return not self._chunks or t_s > self._chunks[-1].end_s + 1e-9

    def age_s(self, t_s: float) -> float:
        """当前时刻超出最新动作块终点的时长（未超出为 0；没有动作块为 inf）。"""
        if not self._chunks:
            return float("inf")
        return max(0.0, t_s - self._chunks[-1].end_s)

    def action_at(self, t_s: float) -> FloatArray:
        if not self._chunks:
            raise ValidationError("还没有动作块")
        if self.mode == "latest":
            return interpolate(self._chunks[-1], t_s)
        active = [c for c in self._chunks if c.stamp_s <= t_s + 1e-9 and t_s <= c.end_s + 1e-9]
        if not active:
            return interpolate(self._chunks[-1], t_s)
        weights = np.exp(-self.ensemble_k * np.arange(len(active), dtype=np.float64))
        weights /= weights.sum()
        values = np.stack([interpolate(c, t_s) for c in active])
        return np.asarray(weights @ values, dtype=np.float64)
