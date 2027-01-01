#!/usr/bin/env python3
"""备份与恢复（企业待办 E9）：换机器人 / 重装系统后，场所配置、地图、账号、区域、长期记忆一键迁移。

    python tools/backup_restore.py backup  --data-dir $EMB_DATA_DIR --out backup-robot01.tar.gz [--with-logs]
    python tools/backup_restore.py verify  --file backup-robot01.tar.gz
    python tools/backup_restore.py restore --file backup-robot01.tar.gz --data-dir /var/lib/emb-robot [--dry-run]

内容（默认不含遥测 / 飞行记录 / 图像，体积小、隐私友好）：
- `configs/nav/*.yaml`、`configs/maps/`、`configs/calib/`、`configs/perception/*.yaml`；
- `$DATA/product/`（账号、例行任务、区域、隐私设置、能耗模型、开箱进度、配置快照）；
- `$DATA/memory/`（长期记忆、抓法历史）；`$DATA/maps/`（长期建图后的新版本地图）；`$DATA/perception/`（教的物体）；
- `MANIFEST.json`：每个文件 sha256 + 版本 + 时间，恢复前逐个校验。

恢复：先校验 → 已存在的文件先备份到 `<原名>.before_restore` → 写入；拒绝包内的绝对路径 / `..` / 链接。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIG_GLOBS = [
    "configs/nav/*.yaml",
    "configs/maps/**/*",
    "configs/calib/**/*",
    "configs/perception/*.yaml",
    "configs/safety/*.json",
]
DATA_DIRS = ["product", "memory", "maps", "perception", "audit"]
LOG_DIRS = ["robot_logs", "flight_records"]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def collect(data: Path, with_logs: bool) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for g in CONFIG_GLOBS:
        for p in ROOT.glob(g):
            if p.is_file():
                files[str(Path("repo") / p.relative_to(ROOT))] = p
    for d in DATA_DIRS + (LOG_DIRS if with_logs else []):
        base = data / d
        if base.is_dir():
            for p in base.rglob("*"):
                if not p.is_file() or p.name.endswith(".tmp"):
                    continue
                # 图像帧（npz）只在 --with-logs 时带上（体积大、含隐私）
                if p.suffix == ".npz" and not with_logs:
                    continue
                files[str(Path("data") / p.relative_to(data))] = p
    return files


def cmd_backup(a: argparse.Namespace) -> int:
    data = Path(a.data_dir)
    files = collect(data, a.with_logs)
    manifest = {
        "created": time.time(),
        "host": os.uname().nodename,
        "with_logs": a.with_logs,
        "files": {},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        for arc, p in sorted(files.items()):
            b = p.read_bytes()
            manifest["files"][arc] = {
                "sha256": _sha(b),
                "size": len(b),
                "mode": oct(p.stat().st_mode & 0o777),
            }
            ti = tarfile.TarInfo(arc)
            ti.size, ti.mtime, ti.mode = len(b), int(p.stat().st_mtime), p.stat().st_mode & 0o777
            tar.addfile(ti, io.BytesIO(b))
        mb = json.dumps(manifest, ensure_ascii=False, indent=1).encode()
        ti = tarfile.TarInfo("MANIFEST.json")
        ti.size, ti.mtime = len(mb), int(time.time())
        tar.addfile(ti, io.BytesIO(mb))
    os.chmod(out, 0o600)  # 含账号库（口令哈希）与审计日志
    print(f"已备份 {len(files)} 个文件 → {out}（权限 0600，请妥善保管）")
    return 0


def _read(path: Path) -> tuple[dict, dict[str, bytes]]:
    blobs: dict[str, bytes] = {}
    with tarfile.open(path, "r:gz") as tar:
        for m in tar.getmembers():
            parts = Path(m.name).parts
            if (
                not m.isfile()
                or m.name.startswith("/")
                or ".." in parts
                or (parts[0] not in ("repo", "data") and m.name != "MANIFEST.json")
            ):
                raise ValueError(f"备份包含不安全的条目：{m.name}")
            f = tar.extractfile(m)
            if f is not None:
                blobs[m.name] = f.read()
    manifest = json.loads(blobs.pop("MANIFEST.json", b"{}"))
    return manifest, blobs


def verify(path: Path) -> list[str]:
    try:
        manifest, blobs = _read(path)
    except (tarfile.TarError, ValueError, OSError) as exc:
        return [f"读不了备份：{exc}"]
    errs = []
    for arc, info in manifest.get("files", {}).items():
        if arc not in blobs:
            errs.append(f"缺少 {arc}")
        elif _sha(blobs[arc]) != info["sha256"]:
            errs.append(f"{arc} 校验失败")
    extra = set(blobs) - set(manifest.get("files", {}))
    errs += [f"清单外的文件 {e}" for e in sorted(extra)]
    return errs


def cmd_verify(a: argparse.Namespace) -> int:
    errs = verify(Path(a.file))
    print("✓ 备份完整" if not errs else "\n".join(f"✗ {e}" for e in errs))
    return 1 if errs else 0


def cmd_restore(a: argparse.Namespace) -> int:
    errs = verify(Path(a.file))
    if errs:
        print("备份校验失败，拒绝恢复：\n" + "\n".join(errs), file=sys.stderr)
        return 1
    manifest, blobs = _read(Path(a.file))
    data = Path(a.data_dir)
    n = 0
    for arc, b in sorted(blobs.items()):
        top, rest = arc.split("/", 1)
        dst = (ROOT / rest) if top == "repo" else (data / rest)
        base = (ROOT if top == "repo" else data).resolve()
        if base not in dst.resolve().parents:
            print(f"跳过越界路径 {arc}", file=sys.stderr)
            continue
        print(("[dry-run] " if a.dry_run else "") + f"{arc} → {dst}")
        if a.dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.replace(dst.with_name(dst.name + ".before_restore"))
        dst.write_bytes(b)
        mode = manifest["files"][arc].get("mode")
        if mode:
            os.chmod(dst, int(mode, 8))
        n += 1
    print(f"已恢复 {n} 个文件；重启服务后生效（已存在的文件备份为 *.before_restore）")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("backup")
    p.add_argument("--data-dir", default=os.environ.get("EMB_DATA_DIR", str(ROOT / "outputs")))
    p.add_argument("--out", required=True)
    p.add_argument("--with-logs", action="store_true")
    p.set_defaults(func=cmd_backup)
    p = sub.add_parser("verify")
    p.add_argument("--file", required=True)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("restore")
    p.add_argument("--file", required=True)
    p.add_argument("--data-dir", default=os.environ.get("EMB_DATA_DIR", str(ROOT / "outputs")))
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_restore)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
