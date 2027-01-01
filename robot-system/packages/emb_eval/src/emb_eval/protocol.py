"""评测协议：条件 × 每条件试验次数 → 确定性的试验序列（方案 0.2.3，ADR-0012）。

配置（`configs/task/<名>.yaml` 的 `protocol` 段）::

    protocol:
      trials_per_condition: 20
      seed: 0
      shuffle: true              # 打乱试验顺序，减少时间漂移（光照、温度）带来的偏差
      conditions:
        - name: seen_center
          params: {goal_q_rad: [0.4, -0.3, 0.2]}
        - name: unseen_edge
          params: {goal_q_rad: [1.2, 0.6, -0.5], noise_rad: 0.05}

协议写定后不再修改；需要改就新建一个协议文件，保证历史结果可比。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from emb_core.errors import ConfigError


@dataclass(frozen=True)
class Condition:
    """一个评测条件（如"未见物体 + 边缘位置"）。"""

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ConfigError("评测条件必须有 name")
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))


@dataclass(frozen=True)
class Trial:
    """一次试验：全局序号、条件、该条件内的序号、随机种子。"""

    index: int
    condition: Condition
    repeat: int
    seed: int


@dataclass(frozen=True)
class EvalProtocol:
    conditions: tuple[Condition, ...]
    trials_per_condition: int
    seed: int = 0
    shuffle: bool = False

    def __post_init__(self) -> None:
        if not self.conditions:
            raise ConfigError("评测协议至少需要一个条件")
        if self.trials_per_condition < 1:
            raise ConfigError("trials_per_condition 至少为 1")
        names = [c.name for c in self.conditions]
        if len(set(names)) != len(names):
            raise ConfigError(f"评测条件重名：{names}")

    @property
    def total_trials(self) -> int:
        return len(self.conditions) * self.trials_per_condition

    def trials(self) -> list[Trial]:
        """生成试验序列。同一协议每次生成的序列完全相同。"""
        ss = np.random.SeedSequence(self.seed)
        seeds = ss.generate_state(self.total_trials, dtype=np.uint32)
        order: list[tuple[Condition, int]] = [
            (c, r) for c in self.conditions for r in range(self.trials_per_condition)
        ]
        if self.shuffle:
            perm = np.random.default_rng(self.seed).permutation(len(order))
            order = [order[int(i)] for i in perm]
        return [
            Trial(index=i, condition=c, repeat=r, seed=int(seeds[i]))
            for i, (c, r) in enumerate(order)
        ]

    def fingerprint(self) -> str:
        """协议内容的短哈希，写进报告，用于判断两份报告是否可比。"""
        payload = {
            "conditions": [{"name": c.name, "params": dict(c.params)} for c in self.conditions],
            "trials_per_condition": self.trials_per_condition,
            "seed": self.seed,
            "shuffle": self.shuffle,
        }
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> EvalProtocol:
        known = {"conditions", "trials_per_condition", "seed", "shuffle"}
        unknown = set(d) - known
        if unknown:
            raise ConfigError(f"protocol 含未知字段：{sorted(unknown)}")
        raw = d.get("conditions")
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ConfigError("protocol.conditions 必须是列表")
        conditions = []
        for item in raw:
            if not isinstance(item, Mapping) or "name" not in item:
                raise ConfigError(f"评测条件格式应为 {{name, params}}：{item!r}")
            conditions.append(Condition(str(item["name"]), dict(item.get("params") or {})))
        try:
            return EvalProtocol(
                conditions=tuple(conditions),
                trials_per_condition=int(d.get("trials_per_condition", 20)),
                seed=int(d.get("seed", 0)),
                shuffle=bool(d.get("shuffle", False)),
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"protocol 字段类型错误：{exc}") from exc
