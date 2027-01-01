#!/usr/bin/env python3
"""版本清单（迭代 v72）：一份 JSON 说清"这次交付的是什么"。只读文件，不连接设备、不启动仿真，秒级。

    python tools/release_manifest.py --experiment humanoid_real_full --out outputs/release_manifest.json

内容：软件版本与 git 提交（读 .git，不调用 git 命令）、硬件描述 revision 与摘要、导航配置 schema 版本、
能力目录的验证状态汇总、错误码数量、可选：评测基线装配清单的指纹。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))


def _git_head() -> dict[str, str]:
    """读 .git/HEAD（不调用 git）。"""
    g = ROOT / ".git"
    try:
        head = (g / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:]
            p = g / ref
            sha = p.read_text(encoding="utf-8").strip() if p.is_file() else ""
            if not sha and (g / "packed-refs").is_file():
                for line in (g / "packed-refs").read_text(encoding="utf-8").splitlines():
                    if line.endswith(" " + ref):
                        sha = line.split()[0]
            return {"branch": ref.rsplit("/", 1)[-1], "commit": sha[:12]}
        return {"branch": "(detached)", "commit": head[:12]}
    except OSError:
        return {"branch": "", "commit": ""}


def build(experiment: str) -> dict[str, Any]:
    from emb_apps.capabilities import load_catalog
    from emb_apps.explain import catalog
    from emb_core.config import load_experiment, load_nav
    from emb_core.hardware import HardwareSpec, default_spec_path
    from emb_core.schema import NAV_SCHEMA_VERSION

    configs = ROOT / "configs"
    cfg = load_experiment(experiment, config_root=configs)
    out: dict[str, Any] = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": experiment,
    }
    try:
        import tomllib

        ver = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
    except Exception:
        ver = "?"
    out["software"] = {"version": ver, **_git_head()}
    hp = default_spec_path(
        configs, str(dict(cfg.get("robot") or {}).get("hardware", "wheeled_humanoid"))
    )
    out["hardware"] = HardwareSpec.load(hp).summary() if hp.is_file() else None
    nav = load_nav(configs, str(cfg["nav"])) if cfg.get("nav") else {}
    out["nav"] = {
        "name": cfg.get("nav"),
        "schema_version": nav.get("schema_version", NAV_SCHEMA_VERSION),
        "supported_schema_version": NAV_SCHEMA_VERSION,
    }
    caps = load_catalog(configs)
    by: dict[str, list[str]] = {}
    for c in caps:
        by.setdefault(str(c["status"]), []).append(str(c["id"]))
    out["capabilities"] = by
    out["error_codes"] = len(catalog())
    base = ROOT / "docs" / "experiments" / "baselines" / "humanoid_manifest.json"
    if base.is_file():
        from emb_apps.assembly import manifest_fingerprint

        out["eval_baseline_fingerprint"] = manifest_fingerprint(
            json.loads(base.read_text(encoding="utf-8"))
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", "-e", default="humanoid_real_full")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    text = json.dumps(build(a.experiment), ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
