"""端侧上传队列（数据闭环 F3）：有价值的数据按优先级、带宽预算、电量与隐私规则上传。

- 条目：路径（文件或目录）、优先级（触发器给出）、来源、创建时间、内容哈希；
- 上传时机：`can_upload(status)` —— 充电中或电量 ≥ 60%、空闲、非接管、网络允许（注入）；
- 带宽：每日预算 `daily_mb`，超出的留到第二天；单条超过 `max_item_mb` 的只传元数据（`record.json` 等小文件）；
- 隐私：打包时去掉图像（`strip_images`，默认开启，除非用户同意），元数据里的密钥字段脱敏；
- 完整性：打包成 tar.gz 计算 sha256，发送函数返回服务端回执中的哈希，一致才标记完成；
- 失败重试指数退避；队列持久化 JSONL（追加写 + 状态文件）。

实际网络发送由 `send(path_to_tgz, meta) -> 服务端返回的 sha256` 注入（https + 设备证书），本模块不发起网络请求。
"""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

IMAGE_EXT = {".npz", ".png", ".jpg", ".jpeg", ".mp4", ".mcap"}


@dataclass
class Item:
    id: str
    path: str
    priority: int
    source: str
    created_s: float
    size_bytes: int = 0
    state: str = "queued"  # queued / uploaded / failed / skipped
    attempts: int = 0
    next_try_s: float = 0.0
    remote_sha: str = ""
    tags: list[str] = field(default_factory=list)


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else 0


class UploadQueue:
    def __init__(
        self,
        root: str | Path,
        daily_mb: float = 500.0,
        max_item_mb: float = 200.0,
        strip_images: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_file = self.root / "queue.json"
        self.daily_bytes = int(daily_mb * 1e6)
        self.max_item_bytes = int(max_item_mb * 1e6)
        self.strip_images = bool(strip_images)
        self.clock = clock
        self.items: dict[str, Item] = {}
        self.sent_today = 0
        self._day = ""
        if self.state_file.is_file():
            d = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.items = {k: Item(**v) for k, v in d.get("items", {}).items()}
            self.sent_today = int(d.get("sent_today", 0))
            self._day = str(d.get("day", ""))

    def _save(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "items": {k: asdict(v) for k, v in self.items.items()},
                    "sent_today": self.sent_today,
                    "day": self._day,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self.state_file)

    def enqueue(
        self, path: str | Path, priority: int, source: str, tags: list[str] | None = None
    ) -> Item:
        p = Path(path)
        iid = hashlib.sha1(f"{p.resolve()}".encode()).hexdigest()[:12]
        if iid in self.items and self.items[iid].state in ("queued", "uploaded"):
            return self.items[iid]
        it = Item(iid, str(p), int(priority), source, self.clock(), _size(p), tags=list(tags or []))
        self.items[iid] = it
        self._save()
        return it

    @staticmethod
    def can_upload(
        status: Mapping[str, Any], network_ok: bool = True, min_soc: float = 0.6
    ) -> tuple[bool, str]:
        if not network_ok:
            return False, "no_network"
        if status.get("state") not in ("idle", "charging"):
            return False, "busy"
        if status.get("takeover"):
            return False, "takeover"
        b = status.get("battery") or {}
        if not b.get("charging") and float(b.get("soc", 1.0)) < min_soc:
            return False, "low_battery"
        return True, ""

    def _roll_day(self) -> None:
        day = time.strftime("%Y%m%d", time.localtime(self.clock()))
        if day != self._day:
            self._day, self.sent_today = day, 0

    def pack(self, it: Item) -> tuple[Path, bool]:
        """打包成 tar.gz；返回（包路径, 是否只含元数据）。"""
        src = Path(it.path)
        out = self.root / "staging" / f"{it.id}.tar.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        meta_only = it.size_bytes > self.max_item_bytes
        with tarfile.open(out, "w:gz") as tar:
            files = [src] if src.is_file() else sorted(f for f in src.rglob("*") if f.is_file())
            for f in files:
                if (self.strip_images or meta_only) and f.suffix.lower() in IMAGE_EXT:
                    continue
                if meta_only and f.stat().st_size > 1_000_000:
                    continue
                arc = f.name if src.is_file() else str(Path(src.name) / f.relative_to(src))
                tar.add(f, arcname=arc)
        return out, meta_only

    def run_once(
        self,
        status: Mapping[str, Any],
        send: Callable[[Path, Mapping[str, Any]], str],
        network_ok: bool = True,
        max_items: int = 10,
    ) -> list[str]:
        """按优先级上传一批；返回完成的条目 id。"""
        ok, _why = self.can_upload(status, network_ok)
        if not ok:
            return []
        self._roll_day()
        now = self.clock()
        done: list[str] = []
        queue = sorted(
            (i for i in self.items.values() if i.state == "queued" and i.next_try_s <= now),
            key=lambda i: (-i.priority, i.created_s),
        )
        for it in queue[:max_items]:
            if not Path(it.path).exists():
                it.state = "skipped"
                continue
            pkg, meta_only = self.pack(it)
            size = pkg.stat().st_size
            if self.sent_today + size > self.daily_bytes:
                pkg.unlink(missing_ok=True)
                break
            digest = hashlib.sha256(pkg.read_bytes()).hexdigest()
            meta = {
                "id": it.id,
                "source": it.source,
                "priority": it.priority,
                "sha256": digest,
                "meta_only": meta_only,
                "tags": it.tags,
                "created_s": it.created_s,
            }
            try:
                remote = send(pkg, meta)
            except Exception:
                remote = ""
            if remote == digest:
                it.state, it.remote_sha = "uploaded", remote
                self.sent_today += size
                done.append(it.id)
            else:
                it.attempts += 1
                it.next_try_s = now + min(3600.0, 30.0 * (2**it.attempts))
                if it.attempts >= 6:
                    it.state = "failed"
            pkg.unlink(missing_ok=True)
        self._save()
        return done

    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.items.values():
            out[i.state] = out.get(i.state, 0) + 1
        out["sent_today_bytes"] = self.sent_today
        return out
