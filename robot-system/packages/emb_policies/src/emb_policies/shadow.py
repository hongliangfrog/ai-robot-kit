"""影子模式（数据闭环 D9 / 模型全链路 M9）：新策略在线旁路推理、不控制机器人，只和线上动作比较。

    shadow = ShadowRunner(live_policy, candidate_policy, on_divergence=lambda ev: service._event(**ev))
    loop 用 shadow 作为策略：实际执行的永远是 live 的动作；candidate 在后台线程推理（不拖慢控制循环）

- 分歧度 = 两个动作块前 `k` 步关节位置差的最大值（弧度），或按末端位移（给正运动学）；
- 滑动窗口统计分歧率（分歧度 > 阈值的比例）、P95；超过阈值产生 `shadow_divergence` 事件，
  数据闭环触发器（`configs/data/triggers.yaml`）据此采集片段 → 训练集里补上这些情况；
- `summary()`：给注册表的"影子期"门禁用（分歧率 < 目标才允许进灰度）。
- 候选策略异常 / 超时只记录，**绝不影响**线上动作。
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.interfaces import PolicySpec
from emb_core.types import ActionChunk, Observation


def divergence(a: ActionChunk, b: ActionChunk, k: int = 5) -> float:
    pa = np.asarray(a.positions_rad, float)[:k]
    pb = np.asarray(b.positions_rad, float)[:k]
    n = min(len(pa), len(pb))
    if n == 0 or pa.shape[1:] != pb.shape[1:]:
        return float("inf")
    return float(np.max(np.abs(pa[:n] - pb[:n])))


@dataclass
class ShadowStats:
    window: int = 500
    threshold: float = 0.15
    values: deque[float] = field(default_factory=lambda: deque(maxlen=500))
    errors: int = 0
    dropped: int = 0

    def add(self, d: float) -> None:
        self.values.append(d)

    def summary(self) -> dict[str, Any]:
        v = np.array([x for x in self.values if np.isfinite(x)])
        return {
            "n": int(len(self.values)),
            "errors": self.errors,
            "dropped": self.dropped,
            "divergence_rate": float((v > self.threshold).mean()) if len(v) else None,
            "p95": float(np.percentile(v, 95)) if len(v) else None,
        }


class ShadowRunner:
    """`Policy` 包装：act() 返回 live 的动作，同时把观测丢给后台线程让 candidate 推理并比较。"""

    def __init__(
        self,
        live: Any,
        candidate: Any,
        threshold: float = 0.15,
        k: int = 5,
        on_divergence: Callable[[dict[str, Any]], None] | None = None,
        max_queue: int = 2,
        event_cooldown_s: float = 5.0,
    ) -> None:
        self.live, self.candidate = live, candidate
        self.k = int(k)
        self.stats = ShadowStats(threshold=float(threshold))
        self.on_divergence = on_divergence
        self._q: queue.Queue[tuple[Observation, ActionChunk]] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._cool = float(event_cooldown_s)
        self._last_ev = -1e9
        self._th = threading.Thread(target=self._loop, name="shadow-policy", daemon=True)
        self._th.start()

    @property
    def spec(self) -> PolicySpec:
        s: PolicySpec = self.live.spec
        return s

    def reset(self) -> None:
        self.live.reset()
        try:
            self.candidate.reset()
        except Exception:
            self.stats.errors += 1

    def act(self, obs: Observation) -> ActionChunk:
        out: ActionChunk = self.live.act(obs)
        try:
            self._q.put_nowait((obs, out))
        except queue.Full:
            self.stats.dropped += 1  # 候选太慢：丢弃，不阻塞控制循环
        return out

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                obs, live_out = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                cand = self.candidate.act(obs)
                d = divergence(live_out, cand, self.k)
            except Exception:
                self.stats.errors += 1
                continue
            self.stats.add(d)
            now = time.monotonic()
            if (
                d > self.stats.threshold
                and self.on_divergence is not None
                and now - self._last_ev >= self._cool
            ):
                self._last_ev = now
                try:
                    self.on_divergence(
                        {"kind": "shadow_divergence", "divergence": round(d, 4), "t": obs.stamp_s}
                    )
                except Exception:
                    pass

    def drain(self, timeout_s: float = 2.0) -> None:
        t0 = time.monotonic()
        while not self._q.empty() and time.monotonic() - t0 < timeout_s:
            time.sleep(0.01)
        time.sleep(0.02)

    def close(self) -> None:
        self._stop.set()
        self._th.join(timeout=1.0)
