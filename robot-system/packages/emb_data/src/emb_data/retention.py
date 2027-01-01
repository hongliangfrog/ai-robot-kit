"""数据保留与清理（产品待办 P5）：遥测、飞行记录、诊断包、接管记录不能无限增长。

策略（每个目录一条规则）：
- `max_age_days`：超过天数的删除；
- `max_total_mb`：总量超过配额时从最旧的开始删，直到低于配额；
- `keep_min`：至少保留最近 N 个（刚出的故障现场不能被清掉）；
- 磁盘剩余 < `min_free_mb` 时进入紧急模式：所有规则的配额减半再清一次。

条目 = 目录下的一级文件或子目录（飞行记录一个目录一条）。只删规则里列出的目录下的内容，
路径必须在 `root` 之下（防止配置错误删到别处）。返回删除清单（写审计日志）。
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rule:
    subdir: str
    max_age_days: float = 30.0
    max_total_mb: float = 2048.0
    keep_min: int = 5


DEFAULT_RULES: tuple[Rule, ...] = (
    Rule("robot_logs", 30, 2048, 5),
    Rule("flight_records", 60, 4096, 20),
    Rule("diagnostics", 30, 1024, 3),
    Rule("upload_queue", 14, 1024, 0),
    Rule("data_engine/takeovers", 180, 1024, 20),
)


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _remove(p: Path) -> None:
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    else:
        p.unlink(missing_ok=True)


def apply_rules(
    root: str | Path,
    rules: Sequence[Rule] = DEFAULT_RULES,
    now_s: float | None = None,
    min_free_mb: float = 1024.0,
    free_mb: Callable[[Path], float] | None = None,
) -> list[str]:
    base = Path(root).resolve()
    now = time.time() if now_s is None else float(now_s)
    free = free_mb or (lambda p: shutil.disk_usage(p).free / 1e6)
    removed: list[str] = []
    emergency = base.is_dir() and free(base) < min_free_mb
    for r in rules:
        d = (base / r.subdir).resolve()
        # 只清理 root 之下的子目录（配置写错也不会删到别处；root 本身不作为清理对象）
        if not d.is_dir() or base not in d.parents:
            continue
        items = sorted(d.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)  # 新 → 旧
        quota = r.max_total_mb * (0.5 if emergency else 1.0) * 1e6
        age = r.max_age_days * (0.5 if emergency else 1.0) * 86400
        total = 0
        for i, p in enumerate(items):
            sz = _size(p)
            old = now - p.stat().st_mtime > age
            over = total + sz > quota
            if i >= r.keep_min and (old or over):
                _remove(p)
                removed.append(str(p))
                continue
            total += sz
    return removed


def rules_from_config(cfg: Mapping[str, Mapping[str, float]] | None) -> tuple[Rule, ...]:
    """`{robot_logs: {max_age_days: 7}, ...}` 覆盖默认规则。"""
    if not cfg:
        return DEFAULT_RULES
    out = []
    for r in DEFAULT_RULES:
        o = dict(cfg.get(r.subdir) or {})
        out.append(
            Rule(
                r.subdir,
                float(o.get("max_age_days", r.max_age_days)),
                float(o.get("max_total_mb", r.max_total_mb)),
                int(o.get("keep_min", r.keep_min)),
            )
        )
    return tuple(out)
