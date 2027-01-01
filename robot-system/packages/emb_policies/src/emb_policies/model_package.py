"""模型包（模型全链路 M8）：一个文件交付一个模型——权重 + 规格 + 归一化统计 + 训练卡片 + 签名。

格式：tar（不压缩，权重本身已紧凑）
    manifest.json   {name, skill, version, format, files: {名: sha256}, spec, created}
    model.*         权重（npz / onnx / safetensors …）
    train_card.json 训练卡片
    signature       HMAC-SHA256(manifest.json)（设备上用与 OTA 相同的密钥验证）

`verify(path, key)`：签名 + 每个文件哈希 + 训练卡片注册前检查；任何一项失败都拒绝加载。
解包使用安全解压（拒绝绝对路径、..、符号链接）。
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import tarfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

FORMATS = ("npz_mlp", "onnx", "lerobot", "runtime_linear")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build(
    out: str | Path,
    name: str,
    skill: str,
    version: str,
    fmt: str,
    model_file: str | Path,
    spec: Mapping[str, Any],
    card_file: str | Path,
    key: bytes,
    extra: Mapping[str, str | Path] | None = None,
) -> Path:
    if fmt not in FORMATS:
        raise ValueError(f"format 应为 {FORMATS}")
    if len(key) < 16:
        raise ValueError("签名密钥至少 16 字节")
    files: dict[str, bytes] = {
        f"model{Path(model_file).suffix}": Path(model_file).read_bytes(),
        "train_card.json": Path(card_file).read_bytes(),
    }
    for k, p in dict(extra or {}).items():
        if "/" in k or k.startswith("."):
            raise ValueError(f"文件名不合法：{k}")
        files[k] = Path(p).read_bytes()
    manifest = {
        "name": name,
        "skill": skill,
        "version": version,
        "format": fmt,
        "spec": dict(spec),
        "files": {k: _sha(v) for k, v in sorted(files.items())},
        "created": time.time(),
    }
    mbytes = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()
    sig = hmac.new(key, mbytes, hashlib.sha256).hexdigest().encode()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w") as tar:
        for name_, data in [("manifest.json", mbytes), ("signature", sig), *sorted(files.items())]:
            ti = tarfile.TarInfo(name_)
            ti.size, ti.mtime = len(data), 0
            tar.addfile(ti, io.BytesIO(data))
    return out


def _read(path: Path) -> dict[str, bytes]:
    out = {}
    with tarfile.open(path, "r") as tar:
        for m in tar.getmembers():
            if (
                not m.isfile()
                or m.name.startswith("/")
                or ".." in Path(m.name).parts
                or "/" in m.name
            ):
                raise ValueError(f"模型包含不安全的条目：{m.name}")
            f = tar.extractfile(m)
            if f is not None:
                out[m.name] = f.read()
    return out


def verify(path: str | Path, key: bytes) -> tuple[bool, list[str], dict[str, Any]]:
    errs: list[str] = []
    try:
        files = _read(Path(path))
    except (tarfile.TarError, ValueError, OSError) as exc:
        return False, [f"读不了模型包：{exc}"], {}
    mb, sig = files.get("manifest.json"), files.get("signature", b"")
    if mb is None:
        return False, ["缺少 manifest.json"], {}
    if not hmac.compare_digest(sig, hmac.new(key, mb, hashlib.sha256).hexdigest().encode()):
        errs.append("签名无效")
    manifest = json.loads(mb.decode())
    for name, digest in manifest.get("files", {}).items():
        if name not in files:
            errs.append(f"缺少文件 {name}")
        elif _sha(files[name]) != digest:
            errs.append(f"{name} 哈希不一致")
    if "train_card.json" not in files:
        errs.append("缺少训练卡片")
    elif not errs:
        card = json.loads(files["train_card.json"].decode())
        problems = []
        if card.get("env", {}).get("git_dirty"):
            problems.append("训练时代码有未提交改动（不可复现）")
        if card.get("parity") and not card["parity"].get("passed", False):
            problems.append("一致性检查未通过")
        if not card.get("eval"):
            problems.append("没有离线评测结果")
        errs += [f"训练卡片：{p}" for p in problems]
    return not errs, errs, manifest


def extract(path: str | Path, dst: str | Path, key: bytes) -> dict[str, Any]:
    ok, errs, manifest = verify(path, key)
    if not ok:
        raise ValueError("模型包校验失败：" + "；".join(errs))
    d = Path(dst)
    d.mkdir(parents=True, exist_ok=True)
    for name, data in _read(Path(path)).items():
        (d / name).write_bytes(data)
    return manifest
