"""运行时配置快照（产品待办 P12）：配置变更可追溯、可对比、可一键回滚。

现场改配置（限速、台面、地点、区域）是故障的常见来源。顶级产品的做法：每次生效的配置都存一个
不可变快照（内容哈希 + 时间 + 谁改的 + 原因），出问题可以看"上次好的时候配置是什么"并回滚。

- `snapshot(cfg, who, why)`：规范化 JSON → sha256 前 12 位为版本号；内容相同不重复存；
- `diff(a, b)`：扁平化 key 路径的增 / 删 / 改；
- `get(version)`、`history()`、`latest()`；`rollback_to(version)` 返回那一版的配置（由调用方生效）。

存储：`<dir>/<version>.json` + `index.jsonl`（追加写）。密钥类字段（token / password / key / secret）
存之前替换为 `***`（配置里本来就不该有，防御性处理）。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_SECRET = re.compile(r"(token|secret|password|passwd|api_key|private_key)", re.IGNORECASE)


def _redact(d: Any) -> Any:
    if isinstance(d, Mapping):
        return {k: ("***" if _SECRET.search(str(k)) else _redact(v)) for k, v in d.items()}
    if isinstance(d, list):
        return [_redact(v) for v in d]
    return d


def canonical(cfg: Mapping[str, Any]) -> str:
    return json.dumps(
        _redact(cfg), sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )


def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(d, Mapping):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = d
    return out


def diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, list[Any]]:
    fa, fb = flatten(_redact(a)), flatten(_redact(b))
    return {
        "added": sorted(k for k in fb if k not in fa),
        "removed": sorted(k for k in fa if k not in fb),
        "changed": sorted([k, fa[k], fb[k]] for k in fa if k in fb and fa[k] != fb[k]),
    }


class ConfigStore:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index = self.dir / "index.jsonl"

    def snapshot(self, cfg: Mapping[str, Any], who: str = "", why: str = "") -> str:
        body = canonical(cfg)
        version = hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]
        p = self.dir / f"{version}.json"
        last = self.latest()
        if not p.is_file():
            p.write_text(body, encoding="utf-8")
        if last != version:
            with self.index.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"version": version, "t": round(time.time(), 3), "who": who, "why": why},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return version

    def history(self) -> list[dict[str, Any]]:
        if not self.index.is_file():
            return []
        out = []
        for line in self.index.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def latest(self) -> str | None:
        h = self.history()
        return h[-1]["version"] if h else None

    def get(self, version: str) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{12}", version):
            raise ValueError("版本号格式错误")
        p = self.dir / f"{version}.json"
        if not p.is_file():
            raise KeyError(version)
        d: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        return d

    def rollback_to(self, version: str, who: str = "") -> dict[str, Any]:
        cfg = self.get(version)
        self.snapshot(cfg, who, f"rollback to {version}")
        return cfg
