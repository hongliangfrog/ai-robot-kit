"""训练数据增强（产业级清单 1.8）：让学习型策略对灯光、相机抖动、状态噪声更鲁棒。

图像（H×W×3 uint8，全部可复现：显式传 `rng`）：
- `color_jitter`：亮度 / 对比度 / 饱和度 / 色调偏移（HSV 空间）；
- `random_shift`：随机平移（边缘复制填充，DrQ 的做法，对视觉策略最有效的单项增强）；
- `random_crop_resize`：随机裁剪后最近邻缩放回原尺寸；
- `gaussian_noise`、`cutout`（随机遮挡块，模拟部分遮挡）。

状态 / 动作：
- `state_noise`：关节状态加高斯噪声；
- `dart_perturb`：DART（Laskey 2017）——采集示教时向执行动作注入噪声、记录专家的"纠正"动作，
  让策略学到从偏离状态恢复（减少复合误差）。这里提供噪声注入器，采集循环使用。
"""

from __future__ import annotations

import numpy as np


def _rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    rr = m & (mx == r)
    gg = m & (mx == g) & ~rr
    bb = m & ~rr & ~gg
    h[rr] = ((g - b)[rr] / d[rr]) % 6
    h[gg] = (b - r)[gg] / d[gg] + 2
    h[bb] = (r - g)[bb] / d[bb] + 4
    h /= 6.0
    s = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    return np.stack([h, s, mx], -1)


def _hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0] * 6, hsv[..., 1], hsv[..., 2]
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    out = np.zeros(hsv.shape, np.float32)
    for k, (a, b, c) in enumerate(
        [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    ):
        m = i == k
        out[..., 0][m], out[..., 1][m], out[..., 2][m] = a[m], b[m], c[m]
    res: np.ndarray = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return res


def color_jitter(
    img: np.ndarray,
    rng: np.random.Generator,
    brightness: float = 0.3,
    contrast: float = 0.3,
    saturation: float = 0.3,
    hue: float = 0.03,
) -> np.ndarray:
    x = img.astype(np.float32)
    x = x * rng.uniform(1 - brightness, 1 + brightness)
    mean = x.mean()
    x = (x - mean) * rng.uniform(1 - contrast, 1 + contrast) + mean
    hsv = _rgb_to_hsv(np.clip(x, 0, 255).astype(np.uint8))
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(1 - saturation, 1 + saturation), 0, 1)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hue, hue)) % 1.0
    return _hsv_to_rgb(hsv)


def random_shift(img: np.ndarray, rng: np.random.Generator, pad: int = 4) -> np.ndarray:
    h, w = img.shape[:2]
    p = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    dy, dx = rng.integers(0, 2 * pad + 1, 2)
    return p[dy : dy + h, dx : dx + w].copy()


def random_crop_resize(
    img: np.ndarray, rng: np.random.Generator, scale: tuple[float, float] = (0.85, 1.0)
) -> np.ndarray:
    h, w = img.shape[:2]
    s = rng.uniform(*scale)
    ch, cw = max(1, int(h * s)), max(1, int(w * s))
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    crop = img[y0 : y0 + ch, x0 : x0 + cw]
    yi = (np.arange(h) * ch / h).astype(int)
    xi = (np.arange(w) * cw / w).astype(int)
    res: np.ndarray = crop[yi][:, xi].copy()
    return res


def gaussian_noise(img: np.ndarray, rng: np.random.Generator, sigma: float = 5.0) -> np.ndarray:
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(
        np.uint8
    )


def cutout(img: np.ndarray, rng: np.random.Generator, frac: float = 0.15) -> np.ndarray:
    h, w = img.shape[:2]
    ch, cw = max(1, int(h * frac)), max(1, int(w * frac))
    y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    out = img.copy()
    out[y0 : y0 + ch, x0 : x0 + cw] = img.reshape(-1, img.shape[-1]).mean(0).astype(img.dtype)
    return out


def state_noise(q: np.ndarray, rng: np.random.Generator, sigma: float = 0.01) -> np.ndarray:
    return np.asarray(q, float) + rng.normal(0, sigma, np.shape(q))


class DartPerturb:
    """DART：执行动作 = 专家动作 + 噪声（记录的标签仍是专家动作）；噪声尺度可按"学生与专家的误差"自适应。"""

    def __init__(
        self, sigma: float = 0.02, rng: np.random.Generator | None = None, adapt: float = 0.1
    ) -> None:
        self.sigma = float(sigma)
        self.rng = rng or np.random.default_rng(0)
        self.adapt = float(adapt)

    def execute(self, expert_action: np.ndarray) -> np.ndarray:
        a = np.asarray(expert_action, float)
        return a + self.rng.normal(0, self.sigma, a.shape)

    def update(self, student_err: float) -> None:
        """学生误差越大，采集时注入越大的噪声（覆盖学生会走到的状态）。"""
        self.sigma = (1 - self.adapt) * self.sigma + self.adapt * float(student_err)
