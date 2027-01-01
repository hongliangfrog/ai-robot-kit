#!/usr/bin/env python3
"""给一次评测结果写 `run_manifest.json`：把数字对回到"哪个代码、哪个模型、什么环境"（收敛计划第 5 步）。

    $EMB_TRAIN_PY tools/run_manifest.py outputs/act_eval/cpp_fp32      # tools/run_act_eval.sh 每次评测后自动调用

读评测目录里的 `config.yaml`（emb eval 写的完整配置），记录：
- 代码：git commit、是否有未提交改动；
- 模型：策略配置里的 `pretrained_path` / `model_path` / `normalizer_path` 及其 sha256（目录则对 model.safetensors 和处理器文件）；
- 环境：Python、关键包版本（运行本工具的解释器里装的，应与评测用的是同一个）、CPU、GPU、PYTHONHASHSEED；
- 结果：report.json 的 sha256 与总体成功率。

`--backfill`：给工具出现之前的旧结果补写，manifest 里标 `backfilled: true`（代码版本取 report.json 里记录的 commit）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy", "mujoco", "onnxruntime", "onnx", "torch", "lerobot", "emb-policies")
MODEL_FILES = (
    "model.safetensors",
    "config.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact(path_str: str) -> dict[str, Any]:
    """文件 → sha256；目录（LeRobot 权重）→ 关键文件各自的 sha256。不存在时如实记录。"""
    p = Path(os.path.expandvars(os.path.expanduser(path_str)))
    if p.is_file():
        return {"path": str(p), "sha256": sha256(p), "bytes": p.stat().st_size}
    if p.is_dir():
        files = {
            f.name: sha256(f)
            for f in sorted(p.iterdir())
            if f.name in MODEL_FILES or f.suffix == ".safetensors"
        }
        return {"path": str(p), "files": files}
    return {"path": str(p), "missing": True}


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10, check=False
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _gpu() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.strip()
        return out.splitlines()[0] if out else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = ""
    return out


def build(run_dir: Path, backfill: bool = False) -> dict[str, Any]:
    cfg_path = run_dir / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.is_file() else {}
    pol = dict((cfg or {}).get("policy") or {})
    models = {
        k: artifact(str(pol[k]))
        for k in ("pretrained_path", "model_path", "normalizer_path")
        if pol.get(k)
    }
    rep_path = run_dir / "report.json"
    rep = json.loads(rep_path.read_text()) if rep_path.is_file() else {}
    meta = rep.get("metadata") or {}
    commit = _git("rev-parse", "--short=12", "HEAD")
    m: dict[str, Any] = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "backfilled": backfill,
        "code": {
            "git_commit": meta.get("git_commit", "") if backfill else commit,
            "git_dirty": None if backfill else bool(_git("status", "--porcelain")),
        },
        "experiment": (cfg or {}).get("name", ""),
        "config_hash": meta.get("config_hash", ""),
        "policy": {
            "type": pol.get("type", ""),
            "impl": pol.get("impl", ""),
            "backend": pol.get("backend", ""),
            "threads": pol.get("threads"),
            "artifacts": models,
        },
        "loop": dict((cfg or {}).get("loop") or {}),
        "environment": {
            "python": platform.python_version(),
            "packages": _versions(),
            "cpu": _cpu(),
            "gpu": _gpu(),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
            # 渲染后端：NVIDIA EGL 跨进程不是逐位相同；软件渲染（EMB_SOFTWARE_RENDER=1）是
            "render": {
                "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
                "software": os.environ.get("LIBGL_ALWAYS_SOFTWARE", "") == "1",
            },
        },
        "result": {
            "report_sha256": sha256(rep_path) if rep_path.is_file() else "",
            "overall": rep.get("overall", {}),
        },
    }
    if backfill:
        m["environment"]["note"] = "补写：环境字段是补写时的环境，不一定是评测当时的"
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--backfill", action="store_true")
    a = ap.parse_args(argv)
    for d in a.run_dirs:
        run = Path(d)
        if not run.is_dir():
            print(f"不是目录：{run}", file=sys.stderr)
            return 2
        m = build(run, a.backfill)
        (run / "run_manifest.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        print(
            f"{run}/run_manifest.json  commit={m['code']['git_commit']}  模型 {len(m['policy']['artifacts'])} 项"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
