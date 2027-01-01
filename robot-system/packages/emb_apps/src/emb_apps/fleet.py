"""机队侧代理（差距 §2 机队与运维）：心跳报文、诊断包、OTA 清单签名校验、远程接管会话。

机器人侧（本模块）与机队服务端之间的契约：服务端本轮不实现，只定义报文格式与校验逻辑，
使服务端可以用任意技术栈实现。所有网络传输由部署方选择（HTTPS + 设备证书），本模块不发起网络请求。

- `heartbeat(...)`：状态、版本、电量、位姿、最近错误码、飞行记录数 → JSON 报文；
- `build_diagnostic_bundle(...)`：日志尾部 + 配置摘要 + 版本 + 最近飞行记录 → zip（**默认不含图像**，隐私）；
- `verify_manifest(...)`：OTA 清单（版本、包哈希、最低兼容版本）用 HMAC-SHA256 验签；
  包文件 SHA-256 与清单一致才允许安装（安装本身由 `deploy/install_robot.sh` 的版本化机制完成）；
- `TakeoverSession`：远程接管——一次性令牌、有效期、同时只允许一个接管者，过期自动失效，接管期间机器人语音提示。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def heartbeat(
    robot_id: str, version: str, status: Mapping[str, Any], flight_records: int = 0
) -> dict[str, Any]:
    fault = status.get("fault_explanation") or {}
    bat = status.get("battery") or {}
    return {
        "schema": 1,
        "robot_id": robot_id,
        "version": version,
        "t": round(time.time(), 3),
        "state": status.get("state"),
        "fault_code": fault.get("code"),
        "battery_soc": bat.get("soc"),
        "pose": status.get("pose"),
        "queue": len(status.get("queue") or []),
        "flight_records": int(flight_records),
    }


def build_diagnostic_bundle(
    out_zip: str | Path,
    files: Sequence[str | Path],
    meta: Mapping[str, Any],
    include_images: bool = False,
    max_bytes: int = 50 * 1024 * 1024,
) -> Path:
    """打包诊断信息。`files` 里的目录会递归；`include_images=False` 时跳过 frames.npz / 图片。"""
    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    skip_ext = {".npz", ".png", ".jpg", ".jpeg"} if not include_images else set()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("meta.json", json.dumps(dict(meta), ensure_ascii=False, indent=1, default=str))
        for f in files:
            p = Path(f)
            items = (
                [p]
                if p.is_file()
                else sorted(q for q in p.rglob("*") if q.is_file())
                if p.is_dir()
                else []
            )
            for q in items:
                if q.suffix.lower() in skip_ext:
                    continue
                size = q.stat().st_size
                if total + size > max_bytes:
                    z.writestr("TRUNCATED.txt", f"超过 {max_bytes} 字节上限，后续文件未打包")
                    return out
                total += size
                arc = q.name if p.is_file() else str(Path(p.name) / q.relative_to(p))
                z.write(q, arc)
    return out


def _canonical(d: Mapping[str, Any]) -> bytes:
    return json.dumps(
        {k: d[k] for k in sorted(d) if k != "signature"},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def sign_manifest(manifest: Mapping[str, Any], key: bytes) -> dict[str, Any]:
    m = dict(manifest)
    m["signature"] = hmac.new(key, _canonical(m), hashlib.sha256).hexdigest()
    return m


def _vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split(".") if x.isdigit())


def verify_manifest(
    manifest: Mapping[str, Any], key: bytes, package: str | Path | None, current_version: str
) -> tuple[bool, str]:
    """验签 + 版本兼容 + 包哈希。返回（是否允许安装, 原因）。"""
    sig = str(manifest.get("signature", ""))
    want = hmac.new(key, _canonical(manifest), hashlib.sha256).hexdigest()
    if not sig or not hmac.compare_digest(sig, want):
        return False, "签名无效"
    for k in ("version", "sha256", "min_version"):
        if k not in manifest:
            return False, f"清单缺少 {k}"
    if _vtuple(current_version) < _vtuple(str(manifest["min_version"])):
        return (
            False,
            f"当前版本 {current_version} 低于最低兼容版本 {manifest['min_version']}（需先升级中间版本）",
        )
    if _vtuple(str(manifest["version"])) <= _vtuple(current_version):
        return False, "不是更新的版本"
    if package is not None:
        h = hashlib.sha256()
        with Path(package).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != str(manifest["sha256"]):
            return False, "安装包哈希与清单不一致"
    return True, ""


@dataclass
class _Session:
    operator: str
    token: str
    expires_s: float


class TakeoverSession:
    """远程接管会话管理：一次只允许一个接管者；令牌一次性下发、到期失效；可主动结束。"""

    def __init__(self, ttl_s: float = 300.0, clock: Any = time.monotonic) -> None:
        self.ttl_s = float(ttl_s)
        self.clock = clock
        self._s: _Session | None = None

    @property
    def active(self) -> bool:
        return self._s is not None and self.clock() < self._s.expires_s

    @property
    def operator(self) -> str | None:
        return self._s.operator if self.active and self._s else None

    def start(self, operator: str) -> str:
        if self.active:
            raise PermissionError(f"已有接管者 {self._s.operator if self._s else ''}")
        tok = secrets.token_urlsafe(24)
        self._s = _Session(operator, tok, self.clock() + self.ttl_s)
        return tok

    def check(self, token: str) -> bool:
        if not self.active or self._s is None:
            return False
        return hmac.compare_digest(token.encode(), self._s.token.encode())

    def extend(self, token: str) -> bool:
        if not self.check(token) or self._s is None:
            return False
        self._s.expires_s = self.clock() + self.ttl_s
        return True

    def end(self, token: str) -> bool:
        if not self.check(token):
            return False
        self._s = None
        return True
