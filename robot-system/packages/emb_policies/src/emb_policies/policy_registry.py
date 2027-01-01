"""策略注册表（差距 §2 学习与数据）：版本管理、离线评测门禁、灰度上线、线上指标回退自动回滚。

新训练的策略不能直接替换线上策略。顶级公司的上线流程：

    注册（训练产物 + 数据集清单哈希）→ 离线评测门禁（成功率 ≥ 基线、安全事件 0）
      → 灰度（按比例把一部分任务交给新策略）→ 线上指标监控（Wilson 下界比较）
      → 持平或更好：全量；显著变差：自动回滚到上一个稳定版本

本模块实现这个状态机（每个技能一套），持久化为 JSON。`choose(skill, key)` 按任务 id 的哈希做确定性分流，
同一任务重试时走同一个版本（便于复现）。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

STAGES = ("registered", "rejected", "canary", "stable", "rolled_back", "retired")


def wilson_lower(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d


@dataclass
class PolicyVersion:
    skill: str
    version: str
    artifact: str  # 模型文件 / 目录
    dataset_digest: str = ""  # 训练集清单哈希（data_engine.Manifest.digest）
    stage: str = "registered"
    offline_success: float = 0.0
    offline_safety_events: int = 0
    online_ok: int = 0
    online_n: int = 0
    created_s: float = field(default_factory=time.time)
    note: str = ""


@dataclass(frozen=True)
class GateConfig:
    min_offline_trials: int = 20
    canary_fraction: float = 0.1
    min_online_trials: int = 30
    regression_margin: float = 0.05  # 新版本 Wilson 下界低于旧版本成功率 - 余量 → 回滚


class PolicyRegistry:
    def __init__(self, path: str | Path, config: GateConfig | None = None) -> None:
        self.path = Path(path)
        self.config = config or GateConfig()
        self.versions: dict[str, dict[str, PolicyVersion]] = {}
        if self.path.is_file():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            for skill, vs in d.items():
                self.versions[skill] = {k: PolicyVersion(**v) for k, v in vs.items()}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {s: {k: asdict(v) for k, v in vs.items()} for s, vs in self.versions.items()},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def _by_stage(self, skill: str, stage: str) -> PolicyVersion | None:
        vs = [v for v in self.versions.get(skill, {}).values() if v.stage == stage]
        return max(vs, key=lambda v: v.created_s) if vs else None

    def stable(self, skill: str) -> PolicyVersion | None:
        return self._by_stage(skill, "stable")

    def canary(self, skill: str) -> PolicyVersion | None:
        return self._by_stage(skill, "canary")

    def register(self, v: PolicyVersion, bootstrap: bool = False) -> PolicyVersion:
        """注册新版本。`bootstrap=True`：该技能还没有稳定版本时直接设为 stable（第一个基线）。"""
        vs = self.versions.setdefault(v.skill, {})
        if v.version in vs:
            raise ValueError(f"{v.skill} 已有版本 {v.version}")
        if bootstrap and self.stable(v.skill) is None:
            v.stage = "stable"
        vs[v.version] = v
        self._save()
        return v

    def offline_gate(
        self, skill: str, version: str, successes: int, trials: int, safety_events: int
    ) -> bool:
        """离线评测门禁：试验数足够、安全事件 0、成功率不低于稳定版（Wilson 下界 ≥ 稳定版离线成功率 - 余量）。"""
        c = self.config
        v = self.versions[skill][version]
        v.offline_success = successes / max(trials, 1)
        v.offline_safety_events = int(safety_events)
        base = self.stable(skill)
        ok = trials >= c.min_offline_trials and safety_events == 0
        if ok and base is not None:
            ok = wilson_lower(successes, trials) >= base.offline_success - c.regression_margin
        v.stage = "canary" if ok else "rejected"
        v.note = "" if ok else f"离线门禁未通过：{successes}/{trials}，安全事件 {safety_events}"
        # 同一技能同时只有一个灰度版本
        if ok:
            for other in self.versions[skill].values():
                if other is not v and other.stage == "canary":
                    other.stage = "retired"
        self._save()
        return ok

    def choose(self, skill: str, task_key: str) -> PolicyVersion | None:
        """按任务 key 的哈希确定性分流：canary_fraction 的任务走灰度版本，其余走稳定版本。"""
        can, st = self.canary(skill), self.stable(skill)
        if can is not None:
            h = int(hashlib.sha1(f"{skill}:{task_key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            if h < self.config.canary_fraction or st is None:
                return can
        return st

    def report(self, skill: str, version: str, ok: bool) -> str:
        """上报一次线上结果；返回该版本的新阶段（可能触发全量 / 回滚）。"""
        c = self.config
        v = self.versions[skill][version]
        v.online_n += 1
        v.online_ok += int(ok)
        if v.stage == "canary" and v.online_n >= c.min_online_trials:
            base = self.stable(skill)
            base_rate = (
                (base.online_ok / base.online_n)
                if base is not None and base.online_n
                else (base.offline_success if base is not None else 0.0)
            )
            new_lower = wilson_lower(v.online_ok, v.online_n)
            new_rate = v.online_ok / v.online_n
            if new_rate < base_rate - c.regression_margin and new_lower < base_rate:
                v.stage = "rolled_back"
                v.note = f"线上回退：{v.online_ok}/{v.online_n} < 基线 {base_rate:.2f}"
            elif new_rate >= base_rate - c.regression_margin:
                if base is not None:
                    base.stage = "retired"
                v.stage = "stable"
        self._save()
        return v.stage
