"""远程策略：通过推理服务调用另一个进程 / 机器上的策略（云端 π0、局域网台式机等）。

对调用方与本地策略完全一样（方案 8.0.6）。策略规格在握手时从服务端获取。
"""

from __future__ import annotations

import os
from typing import Any

from emb_core.interfaces import PolicySpec
from emb_core.registry import BuildContext
from emb_core.types import ActionChunk, Observation
from emb_inference.client import PolicyClient


class RemotePolicy:
    """推理服务客户端包装成 `Policy`。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7450,
        token_env: str = "EMB_INFERENCE_TOKEN",
        timeout_s: float = 5.0,
    ) -> None:
        self._client = PolicyClient(host, port, os.environ.get(token_env, ""), timeout_s)
        self._spec: PolicySpec | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> RemotePolicy:
        return cls(**cfg)

    def _ensure(self) -> PolicySpec:
        if self._spec is None:
            info = self._client.connect()
            s = info["spec"]
            self._spec = PolicySpec(
                action_names=tuple(s["action_names"]),
                image_keys=tuple(s.get("image_keys", ())),
                feature_keys=tuple(s.get("feature_keys", ())),
                horizon=int(s["horizon"]),
                dt_s=float(s["dt_s"]),
            )
        return self._spec

    @property
    def spec(self) -> PolicySpec:
        return self._ensure()

    @property
    def last_round_trip_s(self) -> float:
        return self._client.last_round_trip_s

    def reset(self) -> None:
        self._ensure()
        self._client.reset()

    def act(self, obs: Observation) -> ActionChunk:
        self._ensure()
        return self._client.act(obs)

    def close(self) -> None:
        self._client.close()
