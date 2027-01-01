#!/usr/bin/env python3
"""模型部署（模型全链路 M9）：验签 → 基准门禁 → 注册 → 离线门禁 → 灰度。

    EMB_MODEL_KEY=... python tools/deploy_model.py --package outputs/pkg/pick_student-1.0.0.embpkg \
        --registry $EMB_DATA_DIR/policies/registry.json --successes 58 --trials 60

- 模型包必须验签通过；清单里的基准 `benchmark.passed` 必须为真；一致性报告（若有）全部通过；
- 注册表里没有稳定版本时用 `--bootstrap` 直接设为稳定版（第一次部署）；
- 之后线上结果由 `LearnedSkill` 上报，注册表自动全量或回滚。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--package", required=True)
    ap.add_argument(
        "--registry",
        default=str(Path(os.environ.get("EMB_DATA_DIR", "outputs")) / "policies" / "registry.json"),
    )
    ap.add_argument("--key-env", default="EMB_MODEL_KEY")
    ap.add_argument("--successes", type=int, required=True, help="离线评测成功次数")
    ap.add_argument("--trials", type=int, required=True)
    ap.add_argument("--safety-events", type=int, default=0)
    ap.add_argument("--bootstrap", action="store_true")
    a = ap.parse_args(argv)

    from emb_policies.model_package import read_manifest, verify
    from emb_policies.policy_registry import PolicyRegistry, PolicyVersion

    key = os.environ.get(a.key_env, "").encode()
    ok, why = verify(a.package, key)
    if not ok:
        print(f"✗ 模型包校验失败：{why}", file=sys.stderr)
        return 1
    m = read_manifest(a.package)
    meta = m.get("meta", {})
    bench = meta.get("benchmark") or {}
    if bench and not bench.get("passed", False):
        print(f"✗ 端侧基准未通过：{bench.get('detail')}", file=sys.stderr)
        return 1
    for r in meta.get("parity") or []:
        if not r.get("passed", False):
            print(
                f"✗ 一致性未通过：{r.get('backend')} 最大误差 {r.get('max_abs')}", file=sys.stderr
            )
            return 1
    reg = PolicyRegistry(a.registry)
    reg.register(
        PolicyVersion(
            m["skill"],
            m["version"],
            str(Path(a.package).resolve()),
            str(meta.get("dataset_digest", "")),
            note=m["name"],
        ),
        bootstrap=a.bootstrap,
    )
    passed = reg.offline_gate(m["skill"], m["version"], a.successes, a.trials, a.safety_events)
    v = reg.versions[m["skill"]][m["version"]]
    print(f"{'✓' if passed else '✗'} {m['skill']}@{m['version']} → {v.stage}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
