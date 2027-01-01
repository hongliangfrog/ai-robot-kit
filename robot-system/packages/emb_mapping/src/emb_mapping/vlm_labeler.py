"""视觉语言模型打标签器（能力盘点 §不具备 3：未注册物体叫不出名字）。

实现 `open_vocab.RegionLabeler` 协议：裁剪图 + 候选词表 → [(类别, 分数)]。两种后端，都**不在仓库里下载模型**：

- `VlmChatLabeler`：OpenAI 兼容的多模态 Chat Completions（本地 vLLM / Ollama 部署的 Qwen2.5-VL、MiniCPM-V 等，
  或 https 云服务）。提示词要求模型只从词表里选、输出 JSON，输出不合法 → 返回空列表（上层退回"东西"）；
- `HttpDetectorLabeler`：本地开放词汇检测服务（OWLv2 / Grounding DINO / SAM 3 包一层 HTTP），
  POST `{"image_png_b64", "vocabulary"}` → `{"labels": [[name, score], ...]}`。

安全与隐私：
- 只允许 https 或本机地址（与 `OpenAICompatibleClient` 相同规则）；API key 从环境变量读；
- 只发送**物体裁剪图**（几十像素见方），不发送整帧；
- 超时短（默认 3 s），失败不抛异常、不阻塞感知（返回空列表，记录 `last_error`）；
- `CachingLabeler`：按裁剪图的粗哈希缓存结果，同一物体多帧只问一次。

PNG 编码用标准库（zlib），不引入图像库依赖。
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import struct
import urllib.error
import urllib.request
import zlib
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from emb_core.errors import ConfigError

_ALLOWED_PREFIX = ("https://", "http://127.0.0.1", "http://localhost", "http://[::1]")


def encode_png(rgb: np.ndarray) -> bytes:
    """(H, W, 3) uint8 → PNG 字节（无滤波，zlib 压缩）。"""
    a = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"需要 (H, W, 3) RGB，实际 {a.shape}")
    h, w = int(a.shape[0]), int(a.shape[1])
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _check_url(url: str) -> str:
    if not url.startswith(_ALLOWED_PREFIX):
        raise ConfigError(f"打标签服务必须使用 https 或本机地址：{url}")
    return url.rstrip("/")


def parse_labels(reply: str, vocabulary: Sequence[str]) -> list[tuple[str, float]]:
    """从模型回复中取出 JSON，只保留词表内的类别，分数截到 [0, 1]，按分数降序。"""
    vocab = set(vocabulary)
    m = re.search(r"\{.*\}|\[.*\]", reply, flags=re.DOTALL)
    try:
        d = json.loads(m.group(0) if m else reply)
    except (json.JSONDecodeError, TypeError):
        return []
    items: Any = d.get("labels", []) if isinstance(d, dict) else d
    if isinstance(d, dict) and "label" in d:
        items = [[d.get("label"), d.get("score", 0.5)]]
    out: list[tuple[str, float]] = []
    for it in items if isinstance(items, list) else []:
        try:
            name, score = (
                (it["name"], it.get("score", 0.5)) if isinstance(it, dict) else (it[0], it[1])
            )
            name, score = str(name), float(score)
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if name in vocab and np.isfinite(score):
            out.append((name, float(min(1.0, max(0.0, score)))))
    return sorted(out, key=lambda x: -x[1])


LABEL_PROMPT = (
    "你是机器人的物体识别模块。图片是桌面上一个物体的裁剪。只能从下面的类别里选，最多 3 个，"
    '给出 0~1 的置信度；都不像就返回空列表。只输出 JSON：{{"labels": [["类别", 分数], ...]}}。\n类别：{vocab}'
)


class VlmChatLabeler:
    """OpenAI 兼容多模态接口。`post` 可注入（测试）；默认用 urllib。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "EMB_VLM_API_KEY",
        timeout_s: float = 3.0,
        post: Callable[[str, bytes, dict[str, str]], bytes] | None = None,
    ) -> None:
        self.url = _check_url(base_url) + "/chat/completions"
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = float(timeout_s)
        self._post = post or self._urllib_post
        self.last_error = ""
        self.calls = 0

    def _urllib_post(self, url: str, body: bytes, headers: dict[str, str]) -> bytes:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310（已限制 https / 本机）
            data: bytes = resp.read()
            return data

    def label(self, crop_rgb: np.ndarray, vocabulary: Sequence[str]) -> list[tuple[str, float]]:
        if not vocabulary or np.asarray(crop_rgb).size == 0:
            return []
        img = base64.b64encode(encode_png(crop_rgb)).decode("ascii")
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": LABEL_PROMPT.format(vocab="、".join(vocabulary)),
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{img}"},
                            },
                        ],
                    }
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self.calls += 1
        try:
            data = json.loads(self._post(self.url, body, headers).decode("utf-8"))
            return parse_labels(str(data["choices"][0]["message"]["content"]), vocabulary)
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            KeyError,
            IndexError,
            TypeError,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []


class HttpDetectorLabeler:
    """本地开放词汇检测服务（OWLv2 / Grounding DINO 等）的薄客户端。"""

    def __init__(
        self,
        url: str,
        timeout_s: float = 2.0,
        post: Callable[[str, bytes, dict[str, str]], bytes] | None = None,
    ) -> None:
        self.url = _check_url(url)
        self.timeout_s = float(timeout_s)
        self._post = post or self._urllib_post
        self.last_error = ""

    def _urllib_post(self, url: str, body: bytes, headers: dict[str, str]) -> bytes:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310（已限制 https / 本机）
            data: bytes = resp.read()
            return data

    def label(self, crop_rgb: np.ndarray, vocabulary: Sequence[str]) -> list[tuple[str, float]]:
        if not vocabulary:
            return []
        body = json.dumps(
            {
                "image_png_b64": base64.b64encode(encode_png(crop_rgb)).decode("ascii"),
                "vocabulary": list(vocabulary),
            }
        ).encode("utf-8")
        try:
            reply = self._post(self.url, body, {"Content-Type": "application/json"}).decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError, UnicodeDecodeError) as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return []
        return parse_labels(reply, vocabulary)


class CachingLabeler:
    """缓存：裁剪图缩到 8×8 灰度后的哈希 → 结果。LRU，默认 256 项。"""

    def __init__(self, inner: Any, capacity: int = 256) -> None:
        self.inner = inner
        self.capacity = int(capacity)
        self._cache: OrderedDict[str, list[tuple[str, float]]] = OrderedDict()
        self.hits = 0

    @staticmethod
    def key(crop_rgb: np.ndarray, vocabulary: Sequence[str]) -> str:
        a = np.asarray(crop_rgb, dtype=np.float32)
        if a.size == 0:
            return "empty"
        g = a.mean(axis=2)
        ys = np.linspace(0, g.shape[0] - 1, 8).astype(int)
        xs = np.linspace(0, g.shape[1] - 1, 8).astype(int)
        small = (g[np.ix_(ys, xs)] // 32).astype(np.uint8)
        return hashlib.sha1(small.tobytes() + "|".join(vocabulary).encode()).hexdigest()

    def label(self, crop_rgb: np.ndarray, vocabulary: Sequence[str]) -> list[tuple[str, float]]:
        k = self.key(crop_rgb, vocabulary)
        if k in self._cache:
            self.hits += 1
            self._cache.move_to_end(k)
            return list(self._cache[k])
        out: list[tuple[str, float]] = list(self.inner.label(crop_rgb, vocabulary))
        if out:  # 失败（空）不缓存，下次再问
            self._cache[k] = out
            if len(self._cache) > self.capacity:
                self._cache.popitem(last=False)
        return out
