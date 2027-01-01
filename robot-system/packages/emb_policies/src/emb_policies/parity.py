"""一致性检查（模型全链路 M6）：任何模型变换（导出 ONNX、量化、蒸馏、换推理后端）后都必须过。

    rep = check(reference_fn, candidate_fn, inputs, ParityThresholds(max_abs=0.02, mean_abs=0.005))
    if not rep.passed: 拒绝发布

- 比较逐样本输出：最大绝对误差、平均绝对误差、相对误差、**按动作维度的最大误差**（找出哪个关节差得多）；
- 可选"动作空间"阈值：关节位置误差换算成末端位移（给正运动学函数），比弧度更直观；
- 报告可写进训练卡片 / 模型包。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ParityThresholds:
    max_abs: float = 0.02  # 弧度（关节位置）
    mean_abs: float = 0.005
    max_tcp_m: float | None = None


@dataclass
class ParityReport:
    n: int
    max_abs: float
    mean_abs: float
    rel: float
    per_dim_max: list[float]
    worst_index: int
    max_tcp_m: float | None
    passed: bool
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def check(
    reference: Callable[[np.ndarray], np.ndarray],
    candidate: Callable[[np.ndarray], np.ndarray],
    inputs: Sequence[np.ndarray],
    th: ParityThresholds | None = None,
    fk: Callable[[np.ndarray], np.ndarray] | None = None,
) -> ParityReport:
    t = th or ParityThresholds()
    ref = np.stack([np.asarray(reference(x), np.float64).ravel() for x in inputs])
    cand = np.stack([np.asarray(candidate(x), np.float64).ravel() for x in inputs])
    if ref.shape != cand.shape:
        return ParityReport(
            len(inputs),
            float("inf"),
            float("inf"),
            float("inf"),
            [],
            -1,
            None,
            False,
            [f"输出形状不一致：{ref.shape} vs {cand.shape}"],
        )
    d = np.abs(ref - cand)
    per_sample = d.max(axis=1)
    rel = float(np.linalg.norm(ref - cand) / max(float(np.linalg.norm(ref)), 1e-12))
    tcp = None
    if fk is not None:
        tcp = float(max(np.linalg.norm(fk(r) - fk(c)) for r, c in zip(ref, cand)))
    reasons = []
    if float(d.max()) > t.max_abs:
        reasons.append(f"最大误差 {float(d.max()):.4f} > {t.max_abs}")
    if float(d.mean()) > t.mean_abs:
        reasons.append(f"平均误差 {float(d.mean()):.4f} > {t.mean_abs}")
    if t.max_tcp_m is not None and tcp is not None and tcp > t.max_tcp_m:
        reasons.append(f"末端误差 {tcp:.4f} m > {t.max_tcp_m}")
    return ParityReport(
        len(inputs),
        float(d.max()),
        float(d.mean()),
        rel,
        d.max(axis=0).tolist(),
        int(np.argmax(per_sample)),
        tcp,
        not reasons,
        reasons,
    )
