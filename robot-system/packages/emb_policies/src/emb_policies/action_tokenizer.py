"""动作分词（模型全链路 M3，π0-FAST 思路）：动作块 → 离散 token，便于自回归 / VLA 模型输出。

FAST（Frequency-space Action Sequence Tokenization）：
1. 动作块 (T, D) 先按数据集统计归一化到 [-1, 1]；
2. 每个维度沿时间做 DCT-II（能量集中在低频）；
3. 系数乘缩放因子后四舍五入成整数（高频系数大多变成 0 → 可压缩）；
4. 按"低频优先、维度交错"展平，去掉末尾零 → 变长整数序列；再映射到词表（偏移成非负 token id）。

反分词是逆过程（补零 → 反缩放 → IDCT → 反归一化）。`roundtrip_error` 报告重建误差，
`scale` 越大越精确、token 越多。纯 numpy（DCT 用矩阵实现，T ≤ 100 足够快）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def dct_matrix(n: int) -> np.ndarray:
    """正交 DCT-II 矩阵 C（C @ x 为变换，C.T @ X 为逆变换）。"""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    c = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    c[0] /= np.sqrt(2.0)
    out: np.ndarray = c
    return out


@dataclass
class FastTokenizer:
    low: np.ndarray  # (D,) 归一化下界（数据集 1% 分位）
    high: np.ndarray  # (D,) 上界（99% 分位）
    horizon: int
    scale: float = 10.0
    max_abs: int = 255  # 系数截断：token 词表大小 = 2 * max_abs + 1

    @staticmethod
    def fit(chunks: np.ndarray, scale: float = 10.0, max_abs: int = 255) -> FastTokenizer:
        """`chunks`：(N, T, D) 训练集动作块。"""
        a = np.asarray(chunks, float)
        flat = a.reshape(-1, a.shape[-1])
        lo, hi = np.percentile(flat, 1, axis=0), np.percentile(flat, 99, axis=0)
        hi = np.where(hi - lo < 1e-6, lo + 1e-6, hi)
        return FastTokenizer(lo, hi, int(a.shape[1]), float(scale), int(max_abs))

    @property
    def vocab_size(self) -> int:
        return 2 * self.max_abs + 1

    def _norm(self, x: np.ndarray) -> np.ndarray:
        out: np.ndarray = np.clip(2 * (x - self.low) / (self.high - self.low) - 1, -1.0, 1.0)
        return out

    def _denorm(self, z: np.ndarray) -> np.ndarray:
        out: np.ndarray = (z + 1) / 2 * (self.high - self.low) + self.low
        return out

    def encode(self, chunk: np.ndarray) -> list[int]:
        x = np.asarray(chunk, float)
        if x.shape != (self.horizon, len(self.low)):
            raise ValueError(f"动作块形状应为 {(self.horizon, len(self.low))}，实际 {x.shape}")
        coef = dct_matrix(self.horizon) @ self._norm(x)  # (T, D)，行 = 频率
        q = np.clip(np.round(coef * self.scale), -self.max_abs, self.max_abs).astype(int)
        seq = q.reshape(-1)  # 低频优先、维度交错
        nz = np.nonzero(seq)[0]
        seq = seq[: nz[-1] + 1] if nz.size else seq[:0]
        return [int(v) + self.max_abs for v in seq]

    def decode(self, tokens: list[int]) -> np.ndarray:
        d = len(self.low)
        seq = np.zeros(self.horizon * d)
        vals = np.asarray(tokens, int)[: seq.size] - self.max_abs
        seq[: vals.size] = vals
        coef = seq.reshape(self.horizon, d) / self.scale
        return np.asarray(self._denorm(dct_matrix(self.horizon).T @ coef))

    def roundtrip_error(self, chunks: np.ndarray) -> dict[str, float]:
        a = np.asarray(chunks, float)
        errs, lens = [], []
        for c in a:
            t = self.encode(c)
            lens.append(len(t))
            errs.append(np.abs(self.decode(t) - np.clip(c, self.low, self.high)).max())
        return {
            "max_abs_error": float(np.max(errs)),
            "mean_tokens": float(np.mean(lens)),
            "compression": float(a.shape[1] * a.shape[2] / max(np.mean(lens), 1e-9)),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "horizon": self.horizon,
            "scale": self.scale,
            "max_abs": self.max_abs,
        }

    @staticmethod
    def from_dict(d: dict[str, object]) -> FastTokenizer:
        return FastTokenizer(
            np.asarray(d["low"], float),
            np.asarray(d["high"], float),
            int(d["horizon"]),  # type: ignore[call-overload]
            float(d["scale"]),  # type: ignore[arg-type]
            int(d["max_abs"]),  # type: ignore[call-overload]
        )
