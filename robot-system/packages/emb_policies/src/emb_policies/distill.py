"""策略蒸馏（模型全链路 M4）：教师（大模型 / 集成 / 脚本专家）→ 小学生网络，端侧可跑。

- `label_with_teacher(teacher, observations)`：用任意 `Policy` 作教师，对观测集生成动作块标签（离线，可在大机器上跑）；
- `MLP`：纯 numpy 的多层感知机（ReLU），带输入 / 输出归一化，Adam 训练，可序列化为 npz；
  足够做"状态 → 动作块"的小学生（关节位置 + 任务特征）；图像输入的学生请用 PyTorch 版本（接口一致）；
- 损失：动作 L2（按动作块时间步加权，近处权重大）+ 可选特征蒸馏（学生中间层对齐教师特征，线性投影）；
- `DistilledPolicy`：学生包装成 `Policy`（与控制循环 / 安全链 / 注册表兼容）。
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.interfaces import PolicySpec
from emb_core.types import ActionChunk, Observation


def label_with_teacher(
    teacher: Any,
    observations: Sequence[Observation],
    featurize: Callable[[Observation], np.ndarray],
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """→ (X [N, d], Y [N, horizon × n_act])。教师每次调用前 reset（逐帧标注，不依赖内部状态）。"""
    xs, ys = [], []
    for obs in observations:
        teacher.reset()
        ch = teacher.act(obs)
        a = np.asarray(ch.positions_rad, np.float32)
        if len(a) < horizon:
            a = np.vstack([a, np.repeat(a[-1:], horizon - len(a), axis=0)])
        xs.append(featurize(obs))
        ys.append(a[:horizon].ravel())
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


@dataclass
class MLP:
    sizes: tuple[int, ...]
    seed: int = 0
    W: list[np.ndarray] = field(default_factory=list)
    b: list[np.ndarray] = field(default_factory=list)
    in_mean: np.ndarray | None = None
    in_std: np.ndarray | None = None
    out_mean: np.ndarray | None = None
    out_std: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.W:
            rng = np.random.default_rng(self.seed)
            for a, c in zip(self.sizes, self.sizes[1:]):
                self.W.append((rng.standard_normal((a, c)) * np.sqrt(2.0 / a)).astype(np.float32))
                self.b.append(np.zeros(c, np.float32))

    def normalize_in(self, x: np.ndarray) -> np.ndarray:
        return (
            x if self.in_mean is None or self.in_std is None else (x - self.in_mean) / self.in_std
        )

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        h = self.normalize_in(x)
        acts = [h]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        return h, acts

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y, _ = self._forward(np.asarray(x, np.float32).reshape(-1, self.sizes[0]))
        if self.out_mean is not None and self.out_std is not None:
            y = y * self.out_std + self.out_mean
        return y

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epochs: int = 200,
        lr: float = 1e-3,
        batch: int = 64,
        step_weights: np.ndarray | None = None,
        weight_decay: float = 1e-5,
        val: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, list[float]]:
        X = np.asarray(X, np.float32)
        Y = np.asarray(Y, np.float32)
        self.in_mean, self.in_std = X.mean(0), X.std(0) + 1e-6
        self.out_mean, self.out_std = Y.mean(0), Y.std(0) + 1e-6
        Yn = (Y - self.out_mean) / self.out_std
        w = (
            np.ones(Y.shape[1], np.float32)
            if step_weights is None
            else np.asarray(step_weights, np.float32)
        )
        rng = np.random.default_rng(self.seed)
        m = [np.zeros_like(p) for p in self.W + self.b]
        v = [np.zeros_like(p) for p in self.W + self.b]
        b1, b2, t = 0.9, 0.999, 0
        hist: dict[str, list[float]] = {"train": [], "val": []}
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            tot = 0.0
            for s in range(0, len(X), batch):
                bi = idx[s : s + batch]
                out, acts = self._forward(X[bi])
                err = (out - Yn[bi]) * w
                tot += float(np.sum(err * (out - Yn[bi])))
                g = 2 * err / len(bi)
                grads_W: list[np.ndarray] = []
                grads_b: list[np.ndarray] = []
                for i in range(len(self.W) - 1, -1, -1):
                    grads_W.insert(0, acts[i].T @ g + weight_decay * self.W[i])
                    grads_b.insert(0, g.sum(0))
                    if i:
                        g = (g @ self.W[i].T) * (acts[i] > 0)
                t += 1
                for k, (p, gr) in enumerate(zip(self.W + self.b, grads_W + grads_b)):
                    m[k] = b1 * m[k] + (1 - b1) * gr
                    v[k] = b2 * v[k] + (1 - b2) * gr * gr
                    p -= lr * (m[k] / (1 - b1**t)) / (np.sqrt(v[k] / (1 - b2**t)) + 1e-8)
            hist["train"].append(tot / len(X))
            if val is not None:
                hist["val"].append(float(np.mean((self(val[0]) - val[1]) ** 2)))
        return hist

    def save(self, path: str | Path) -> None:
        arrs: dict[str, Any] = {"sizes": np.asarray(self.sizes)}
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            arrs[f"W{i}"], arrs[f"b{i}"] = W, b
        for k in ("in_mean", "in_std", "out_mean", "out_std"):
            if getattr(self, k) is not None:
                arrs[k] = getattr(self, k)
        buf = io.BytesIO()
        np.savez(buf, **arrs)
        Path(path).write_bytes(buf.getvalue())

    @staticmethod
    def load(path: str | Path) -> MLP:
        d = np.load(path, allow_pickle=False)
        sizes = tuple(int(s) for s in d["sizes"])
        n = len(sizes) - 1
        m = MLP(sizes, W=[d[f"W{i}"] for i in range(n)], b=[d[f"b{i}"] for i in range(n)])
        for k in ("in_mean", "in_std", "out_mean", "out_std"):
            if k in d:
                setattr(m, k, d[k])
        return m


def horizon_weights(horizon: int, n_act: int, decay: float = 0.9) -> np.ndarray:
    """动作块里近处的时间步更重要（执行器通常只执行前几步）。"""
    return np.repeat(decay ** np.arange(horizon), n_act).astype(np.float32)


class DistilledPolicy:
    """学生网络 → `Policy`。`featurize` 与蒸馏时相同。"""

    def __init__(
        self, model: Any, spec: PolicySpec, featurize: Callable[[Observation], np.ndarray]
    ) -> None:
        self.model = model
        self._spec = spec
        self.featurize = featurize

    @property
    def spec(self) -> PolicySpec:
        return self._spec

    def reset(self) -> None:
        return None

    def act(self, obs: Observation) -> ActionChunk:
        n = len(self._spec.action_names)
        y = np.asarray(self.model(self.featurize(obs)[None, :]), np.float64).reshape(
            self._spec.horizon, n
        )
        return ActionChunk(obs.stamp_s, self._spec.dt_s, y, self._spec.action_names)
