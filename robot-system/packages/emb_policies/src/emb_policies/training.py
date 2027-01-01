"""训练规格与训练卡片（模型全链路 M1 / M2）：每个模型都能回答"怎么来的"。

- `TrainSpec`：技能、策略类型、数据集（名 + 摘要）、超参、种子、目标硬件；从 YAML 加载并校验；
- `TrainCard`：训练完成后生成：spec + 代码版本（git 提交、是否有未提交改动）+ 依赖锁哈希 + 环境（Python、平台）
  + 训练指标 + 离线评测 + 量化 / 一致性报告；写成 `train_card.json`，模型包必须带；
- `card_digest`：卡片内容哈希（进注册表 `PolicyVersion.dataset_digest` 之外的另一条追溯线）。
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

POLICY_TYPES = ("act", "smolvla", "diffusion", "mlp_student", "scripted")


@dataclass(frozen=True)
class TrainSpec:
    skill: str
    policy_type: str
    dataset: str
    dataset_digest: str
    hyper: Mapping[str, Any] = field(default_factory=dict)
    seed: int = 0
    target: str = "x86_cpu"  # x86_cpu / jetson_orin / gtx1060 ...
    teacher: str = ""  # 蒸馏时的教师模型（技能@版本）

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> TrainSpec:
        for k in ("skill", "policy_type", "dataset", "dataset_digest"):
            if not d.get(k):
                raise ValueError(f"训练规格缺少 {k}")
        if d["policy_type"] not in POLICY_TYPES:
            raise ValueError(f"policy_type 应为 {POLICY_TYPES}")
        return TrainSpec(
            str(d["skill"]),
            str(d["policy_type"]),
            str(d["dataset"]),
            str(d["dataset_digest"]),
            dict(d.get("hyper") or {}),
            int(d.get("seed", 0)),
            str(d.get("target", "x86_cpu")),
            str(d.get("teacher", "")),
        )

    @staticmethod
    def load(path: str | Path) -> TrainSpec:
        import yaml

        return TrainSpec.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def environment(root: Path) -> dict[str, Any]:
    lock = root / "uv.lock"
    return {
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.is_file() else "",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


@dataclass
class TrainCard:
    spec: TrainSpec
    version: str
    env: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] = field(default_factory=dict)
    quantization: dict[str, Any] = field(default_factory=dict)
    parity: dict[str, Any] = field(default_factory=dict)
    artifact_sha256: str = ""
    created: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["spec"] = asdict(self.spec)
        d["spec"]["hyper"] = dict(self.spec.hyper)
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=1, default=str), encoding="utf-8"
        )

    @staticmethod
    def load(path: str | Path) -> TrainCard:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return TrainCard(
            TrainSpec.from_dict(d["spec"]),
            d["version"],
            d["env"],
            d.get("metrics", {}),
            d.get("eval", {}),
            d.get("quantization", {}),
            d.get("parity", {}),
            d.get("artifact_sha256", ""),
            d.get("created", 0.0),
        )

    def ready_for_registry(self) -> list[str]:
        """注册前检查：返回问题列表（空 = 可以注册）。"""
        errs = []
        if self.env.get("git_dirty"):
            errs.append("训练时代码有未提交改动（不可复现）")
        if not self.artifact_sha256:
            errs.append("没有模型文件哈希")
        if not self.eval:
            errs.append("没有离线评测结果")
        if self.parity and not self.parity.get("passed", False):
            errs.append("导出 / 量化一致性检查未通过")
        return errs


def card_digest(card: TrainCard) -> str:
    return hashlib.sha256(
        json.dumps(card.to_dict(), sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
