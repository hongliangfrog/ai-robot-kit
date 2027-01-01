"""端侧环形缓冲（数据闭环 D2）：常驻记录最近 N 秒的多路数据，触发时按时间窗切片落盘。

- 每路流（`image:head`、`joints`、`pose`、`events`…）一个按时间排序的环形队列，按**时长**与**字节**双上限淘汰；
- `slice(t0, t1, streams)`：取时间窗内的数据（统一时间轴）；
- `dump(hit, out_dir, allow_images)`：切片写成一个片段目录：`clip.json`（元数据 + 小数据）+ 每路图像一个 `.npz`，
  内容寻址（目录名 = 元数据 sha256 前 16 位），重复触发同一窗口不会重复写；
- 隐私：`allow_images=False`（隐私模式 / 隐私区）时跳过图像流。

线程安全（控制循环写、触发线程读），写入 O(1)。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _nbytes(v: Any) -> int:
    if isinstance(v, np.ndarray):
        return int(v.nbytes)
    try:
        return len(json.dumps(v, default=str))
    except (TypeError, ValueError):
        return 64


@dataclass
class _Stream:
    max_s: float
    max_bytes: int
    items: deque = field(default_factory=deque)
    bytes: int = 0


class RingBuffer:
    def __init__(
        self,
        default_s: float = 30.0,
        default_bytes: int = 64 * 1024 * 1024,
        limits: Mapping[str, tuple[float, int]] | None = None,
    ) -> None:
        self.default = (float(default_s), int(default_bytes))
        self.limits = dict(limits or {})
        self._s: dict[str, _Stream] = {}
        self._lock = threading.Lock()

    def push(self, stream: str, t: float, value: Any) -> None:
        with self._lock:
            s = self._s.get(stream)
            if s is None:
                ms, mb = self.limits.get(stream, self.default)
                s = self._s[stream] = _Stream(float(ms), int(mb))
            n = _nbytes(value)
            s.items.append((float(t), value, n))
            s.bytes += n
            while s.items and (s.items[-1][0] - s.items[0][0] > s.max_s or s.bytes > s.max_bytes):
                s.bytes -= s.items.popleft()[2]

    def streams(self) -> list[str]:
        with self._lock:
            return sorted(self._s)

    def slice(
        self, t0: float, t1: float, streams: Sequence[str] = ()
    ) -> dict[str, list[tuple[float, Any]]]:
        with self._lock:
            names = [n for n in self._s if not streams or n in streams]
            return {n: [(t, v) for t, v, _ in self._s[n].items if t0 <= t <= t1] for n in names}

    def dump(
        self,
        hit: Any,
        out_dir: str | Path,
        allow_images: bool = True,
        robot_id: str = "",
        version: str = "",
    ) -> Path | None:
        t0 = hit.t_event + hit.window_s[0]
        t1 = hit.t_event + hit.window_s[1]
        data = self.slice(t0, t1, hit.streams)
        if not any(data.values()):
            return None
        meta: dict[str, Any] = {
            "rule": hit.rule,
            "priority": hit.priority,
            "t_event": hit.t_event,
            "window": [t0, t1],
            "robot_id": robot_id,
            "version": version,
            "event": hit.event,
            "created": time.time(),
            "streams": {},
        }
        arrays: dict[str, dict[str, np.ndarray]] = {}
        small: dict[str, list[Any]] = {}
        for name, items in data.items():
            if not items:
                continue
            is_img = name.startswith("image:")
            if is_img and not allow_images:
                meta["streams"][name] = {"skipped": "privacy"}
                continue
            if isinstance(items[0][1], np.ndarray):
                arrays[name] = {
                    "t": np.array([t for t, _ in items]),
                    "v": np.stack([v for _, v in items]),
                }
                meta["streams"][name] = {"n": len(items), "file": name.replace(":", "_") + ".npz"}
            else:
                small[name] = [[t, v] for t, v in items]
                meta["streams"][name] = {"n": len(items)}
        body = json.dumps(
            {"meta": meta, "data": small}, ensure_ascii=False, default=str, sort_keys=True
        )
        # 内容寻址只看"内容"：去掉写入时刻 created（否则每次调用哈希都不同，重复触发会重复写）；
        # 图像等大数组按字节参与哈希（旧实现只拼了流名，内容不同的片段可能撞名）
        h = hashlib.sha256()
        ident = {k: v for k, v in meta.items() if k != "created"}
        h.update(
            json.dumps(
                {"meta": ident, "data": small}, ensure_ascii=False, default=str, sort_keys=True
            ).encode()
        )
        for name in sorted(arrays):
            h.update(name.encode())
            h.update(np.ascontiguousarray(arrays[name]["t"]).tobytes())
            h.update(np.ascontiguousarray(arrays[name]["v"]).tobytes())
        digest = h.hexdigest()[:16]
        d = Path(out_dir) / f"{time.strftime('%Y%m%d')}_{hit.rule}_{digest}"
        if d.exists():
            return d
        tmp = d.with_name(d.name + ".tmp")
        tmp.mkdir(parents=True, exist_ok=True)
        for name, arr in arrays.items():
            np.savez_compressed(tmp / (name.replace(":", "_") + ".npz"), **arr)
        (tmp / "clip.json").write_text(body, encoding="utf-8")
        tmp.rename(d)
        return d
