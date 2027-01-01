"""接口限流（企业待办 E2）：令牌桶，按客户端（IP）与用户两个维度，登录接口单独更严。

- `TokenBucket(rate, burst)`：每秒补充 `rate` 个令牌，最多 `burst` 个；
- `RateLimiter.allow(key, kind)`：`kind` 选择桶参数（`login` / `write` / `read` / `stream`）；
  返回 (是否允许, 建议等待秒数)；HTTP 层超限返回 429 + `Retry-After`；
- 急停（`/estop`）永远不限流；
- 过期的桶定期清理（防内存增长）。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

LIMITS: dict[str, tuple[float, int]] = {
    "login": (0.2, 5),  # 每 5 秒 1 次，最多连续 5 次
    "write": (5.0, 20),
    "read": (20.0, 60),
    "stream": (0.5, 3),
}
EXEMPT = ("/estop", "/health", "/healthz", "/readyz")


@dataclass
class TokenBucket:
    rate: float
    burst: int
    tokens: float = -1.0
    t: float = 0.0

    def take(self, now: float) -> tuple[bool, float]:
        if self.tokens < 0:
            self.tokens, self.t = float(self.burst), now
        self.tokens = min(float(self.burst), self.tokens + (now - self.t) * self.rate)
        self.t = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True, 0.0
        return False, (1.0 - self.tokens) / self.rate


class RateLimiter:
    def __init__(
        self,
        limits: dict[str, tuple[float, int]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        idle_s: float = 600.0,
    ) -> None:
        self.limits = dict(limits or LIMITS)
        self.clock = clock
        self.idle_s = float(idle_s)
        self._b: dict[tuple[str, str], TokenBucket] = {}
        self._lock = threading.Lock()
        self._last_gc = clock()
        self.rejected = 0

    @staticmethod
    def kind_of(method: str, path: str) -> str:
        if path == "/login":
            return "login"
        if path == "/events/stream":
            return "stream"
        return "read" if method == "GET" else "write"

    def allow(self, key: str, kind: str) -> tuple[bool, float]:
        rate, burst = self.limits.get(kind, self.limits["write"])
        now = self.clock()
        with self._lock:
            b = self._b.get((key, kind))
            if b is None:
                b = self._b[(key, kind)] = TokenBucket(rate, burst)
            ok, wait = b.take(now)
            if not ok:
                self.rejected += 1
            if now - self._last_gc > self.idle_s:
                self._b = {k: v for k, v in self._b.items() if now - v.t < self.idle_s}
                self._last_gc = now
            return ok, wait

    def check(self, method: str, path: str, ip: str, user: str = "") -> tuple[bool, float]:
        if path in EXEMPT:
            return True, 0.0
        kind = self.kind_of(method, path)
        ok, wait = self.allow(f"ip:{ip}", kind)
        if ok and user:
            ok, wait = self.allow(f"user:{user}", kind)
        return ok, wait
