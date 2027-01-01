"""上传队列（数据闭环 D3）：优先级 + 每日字节配额 + 内容寻址去重 + 分块断点续传。

- 队列是一个目录：每个待上传片段一个 `.job.json`（片段路径、优先级、已传块）；进程重启后继续；
- 调度：优先级高的先传；同优先级先来先传；**当天已用字节超过配额时只传 priority ≥ 4 的**（故障现场）；
- 去重：先问服务端 `exists(digest)`，已存在直接完成（换机器人 / 重复触发都不重复传）；
- 分块：每块 `chunk_bytes`，每块单独 sha256，服务端按块确认；中断后从未确认的块继续；
- 传输层由部署方注入（`Transport` 协议：https + 设备证书），本模块不直接联网，测试用内存替身。
"""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol


class Transport(Protocol):
    def exists(self, digest: str) -> bool: ...
    def put_chunk(self, digest: str, index: int, data: bytes, chunk_sha: str) -> bool: ...
    def commit(self, digest: str, n_chunks: int, meta: dict) -> bool: ...


@dataclass
class Job:
    clip: str
    priority: int
    digest: str = ""
    size: int = 0
    done_chunks: list[int] = field(default_factory=list)
    attempts: int = 0
    created: float = field(default_factory=time.time)
    state: str = "queued"  # queued / uploading / done / failed


def pack(clip_dir: Path, out: Path) -> tuple[str, int]:
    """片段目录 → 确定性 tar（排序、固定 mtime），返回 (sha256, 字节数)。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w") as tar:
        for f in sorted(p for p in clip_dir.rglob("*") if p.is_file()):
            ti = tar.gettarinfo(str(f), arcname=str(f.relative_to(clip_dir.parent)))
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
            with f.open("rb") as fh:
                tar.addfile(ti, fh)
    h = hashlib.sha256()
    with out.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest(), out.stat().st_size


class UploadQueue:
    def __init__(
        self,
        queue_dir: str | Path,
        transport: Transport,
        daily_quota_mb: float = 500.0,
        chunk_bytes: int = 4 * 1024 * 1024,
        max_attempts: int = 5,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.dir = Path(queue_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.transport = transport
        self.quota = float(daily_quota_mb) * 1e6
        self.chunk = int(chunk_bytes)
        self.max_attempts = int(max_attempts)
        self.clock = clock
        self._usage = self.dir / "usage.json"

    # ---------------------------------------------------------------- 队列

    def _job_path(self, clip: Path) -> Path:
        return self.dir / (clip.name + ".job.json")

    def enqueue(self, clip_dir: str | Path, priority: int) -> Job:
        clip = Path(clip_dir)
        p = self._job_path(clip)
        if p.is_file():
            return Job(**json.loads(p.read_text(encoding="utf-8")))
        job = Job(str(clip), int(priority))
        self._save(job)
        return job

    def _save(self, job: Job) -> None:
        p = self._job_path(Path(job.clip))
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(job)), encoding="utf-8")
        os.replace(tmp, p)

    def jobs(self) -> list[Job]:
        out = []
        for p in sorted(self.dir.glob("*.job.json")):
            try:
                out.append(Job(**json.loads(p.read_text(encoding="utf-8"))))
            except (OSError, ValueError, TypeError):
                continue
        return out

    def _used_today(self) -> float:
        day = time.strftime("%Y-%m-%d", time.localtime(self.clock()))
        if self._usage.is_file():
            d = json.loads(self._usage.read_text(encoding="utf-8"))
            if d.get("day") == day:
                return float(d.get("bytes", 0))
        return 0.0

    def _add_usage(self, n: int) -> None:
        day = time.strftime("%Y-%m-%d", time.localtime(self.clock()))
        self._usage.write_text(
            json.dumps({"day": day, "bytes": self._used_today() + n}), encoding="utf-8"
        )

    # ---------------------------------------------------------------- 上传

    def pending(self) -> list[Job]:
        js = [j for j in self.jobs() if j.state in ("queued", "uploading")]
        return sorted(js, key=lambda j: (-j.priority, j.created))

    def run_once(self, max_jobs: int = 10) -> dict[str, int]:
        stats = {"done": 0, "dedup": 0, "failed": 0, "deferred": 0}
        for job in self.pending()[:max_jobs]:
            if self._used_today() >= self.quota and job.priority < 4:
                stats["deferred"] += 1
                continue
            r = self._upload(job)
            stats[r] = stats.get(r, 0) + 1
        return stats

    def _upload(self, job: Job) -> str:
        clip = Path(job.clip)
        if not clip.is_dir():
            job.state = "failed"
            self._save(job)
            return "failed"
        tar = self.dir / "staging" / (clip.name + ".tar")
        if not job.digest or not tar.is_file():
            job.digest, job.size = pack(clip, tar)
        job.state, job.attempts = "uploading", job.attempts + 1
        try:
            if self.transport.exists(job.digest):
                job.state = "done"
                self._save(job)
                tar.unlink(missing_ok=True)
                return "dedup"
            n = max(1, -(-job.size // self.chunk))
            with tar.open("rb") as fh:
                for i in range(n):
                    if i in job.done_chunks:
                        continue
                    fh.seek(i * self.chunk)
                    data = fh.read(self.chunk)
                    if not self.transport.put_chunk(
                        job.digest, i, data, hashlib.sha256(data).hexdigest()
                    ):
                        raise OSError(f"块 {i} 上传失败")
                    job.done_chunks.append(i)
                    self._add_usage(len(data))
                    self._save(job)
            meta = (
                json.loads((clip / "clip.json").read_text(encoding="utf-8")).get("meta", {})
                if (clip / "clip.json").is_file()
                else {}
            )
            if not self.transport.commit(job.digest, n, meta):
                raise OSError("提交失败")
        except OSError:
            if job.attempts >= self.max_attempts:
                job.state = "failed"
            self._save(job)
            return "failed"
        job.state = "done"
        self._save(job)
        tar.unlink(missing_ok=True)
        return "done"


class MemoryTransport:
    """内存替身（测试 / 本机演示）：模拟服务端的内容寻址存储。"""

    def __init__(self, fail_chunks: set[int] | None = None) -> None:
        self.objects: dict[str, dict[int, bytes]] = {}
        self.committed: dict[str, dict] = {}
        self.fail_chunks = set(fail_chunks or ())

    def exists(self, digest: str) -> bool:
        return digest in self.committed

    def put_chunk(self, digest: str, index: int, data: bytes, chunk_sha: str) -> bool:
        if index in self.fail_chunks:
            self.fail_chunks.discard(index)
            return False
        if hashlib.sha256(data).hexdigest() != chunk_sha:
            return False
        self.objects.setdefault(digest, {})[index] = data
        return True

    def commit(self, digest: str, n_chunks: int, meta: dict) -> bool:
        parts = self.objects.get(digest, {})
        if len(parts) != n_chunks:
            return False
        blob = b"".join(parts[i] for i in range(n_chunks))
        if hashlib.sha256(blob).hexdigest() != digest:
            return False
        self.committed[digest] = dict(meta)
        return True
