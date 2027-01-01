#!/usr/bin/env python3
"""发布打包（产品待办 P14）：检查 → 打包 → 签名清单，产物可直接给 OTA（`emb_apps.ota`）使用。

    EMB_OTA_KEY=... python tools/release.py --version 2.0.0 --min-version 1.1.0 --out outputs/release
    python tools/release.py --version 2.0.0 --out outputs/release --dry-run       # 只检查

检查（任一失败就不打包）：
- 版本号是 SemVer，且 CHANGELOG.md 有该版本的小节；
- 工作区没有未提交的改动（`--allow-dirty` 跳过，仅限测试包）；
- 包内不含密钥类文件（.env、*.pem、*.key、*token*），不含 outputs/ build/ .venv/；
- 可选 `--gate outputs/soak/summary.json`：长稳门禁通过才发布。

产物：`embodied-robot-<版本>.tar.gz` + `manifest.json`（version / sha256 / min_version / package / 签名）。
签名密钥从环境变量读（不写文件、不进命令行历史）。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "emb_apps" / "src"))
sys.path.insert(0, str(ROOT / "packages" / "emb_core" / "src"))

EXCLUDE_DIRS = {
    ".git",
    "outputs",
    "build",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
}
SECRET = re.compile(r"(^\.env$|\.pem$|\.key$|token|secret|id_rsa)", re.IGNORECASE)
SEMVER = re.compile(r"^\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?$")


def files_to_pack(root: Path) -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
        ).stdout
        rels = [Path(p) for p in out.decode().split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        rels = [p.relative_to(root) for p in root.rglob("*") if p.is_file()]
    return [r for r in rels if not (set(r.parts) & EXCLUDE_DIRS)]


def check(root: Path, version: str, allow_dirty: bool, gate: str | None) -> list[str]:
    errs = []
    if not SEMVER.match(version):
        errs.append(f"版本号不是 SemVer：{version}")
    ch = root / "CHANGELOG.md"
    if not ch.is_file() or f"[{version}]" not in ch.read_text(encoding="utf-8"):
        errs.append(f"CHANGELOG.md 没有 [{version}] 小节")
    if not allow_dirty:
        try:
            st = subprocess.run(
                ["git", "status", "--porcelain"], cwd=root, capture_output=True, check=True
            ).stdout
            if st.strip():
                errs.append("工作区有未提交的改动（正式发布必须来自干净的提交）")
        except (OSError, subprocess.CalledProcessError):
            errs.append("无法读取 git 状态")
    for r in files_to_pack(root):
        if SECRET.search(r.name) and r.name not in ("emb-robot.env.example", ".env.example"):
            errs.append(f"包内含疑似密钥文件：{r}")
    if gate:
        try:
            s = json.loads(Path(gate).read_text(encoding="utf-8"))
            if not s.get("gate_passed"):
                errs.append(f"长稳门禁未通过：{gate}")
        except (OSError, json.JSONDecodeError) as exc:
            errs.append(f"读不了门禁结果 {gate}：{exc}")
    return errs


def build_tarball(root: Path, version: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    pkg = out / f"embodied-robot-{version}.tar.gz"
    with tarfile.open(pkg, "w:gz") as tar:
        for r in sorted(files_to_pack(root)):
            src = root / r
            if src.is_file():
                ti = tar.gettarinfo(str(src), arcname=str(r))
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = ""
                with src.open("rb") as f:
                    tar.addfile(ti, f)
        info = tarfile.TarInfo("VERSION")
        data = (version + "\n").encode()
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return pkg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--version", required=True)
    ap.add_argument("--min-version", default="0.0.0")
    ap.add_argument("--out", default="outputs/release")
    ap.add_argument("--key-env", default="EMB_OTA_KEY")
    ap.add_argument("--gate", default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    errs = check(ROOT, a.version, a.allow_dirty, a.gate)
    for e in errs:
        print(f"✗ {e}", file=sys.stderr)
    if errs:
        return 1
    print(f"✓ 检查通过：{len(files_to_pack(ROOT))} 个文件")
    if a.dry_run:
        return 0
    key = os.environ.get(a.key_env, "").encode()
    if len(key) < 16:
        print(f"✗ 环境变量 {a.key_env} 未设置或太短（签名密钥至少 16 字节）", file=sys.stderr)
        return 1
    from emb_apps.fleet import sign_manifest, verify_manifest

    out = Path(a.out)
    pkg = build_tarball(ROOT, a.version, out)
    digest = hashlib.sha256(pkg.read_bytes()).hexdigest()
    manifest = sign_manifest(
        {"version": a.version, "sha256": digest, "min_version": a.min_version, "package": pkg.name},
        key,
    )
    ok, why = verify_manifest(
        manifest, key, pkg, a.min_version if a.min_version != "0.0.0" else "0.0.0"
    )
    if not ok and "不是更新的版本" not in why:
        print(f"✗ 自检失败：{why}", file=sys.stderr)
        return 1
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"✓ {pkg}（sha256 {digest[:12]}…）\n✓ {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
