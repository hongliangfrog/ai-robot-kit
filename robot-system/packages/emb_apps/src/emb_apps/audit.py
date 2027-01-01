"""审计日志（企业待办 E1）：谁、什么时候、从哪里、做了什么、结果如何；追加写 + 哈希链防篡改。

每条记录：`{seq, t, actor, role, ip, action, target, result, detail, prev, hash}`，
`hash = sha256(prev + 规范化 JSON(除 hash 外的字段))`。任何一条被改 / 删 / 插入，`verify()` 从那条开始报错。

- 按天分文件（`audit-YYYYMMDD.jsonl`），新文件的第一条 `prev` 接上一天最后一条的 hash（跨文件连续）；
- `export(since, until, actor)`：导出 CSV（给客户的合规检查）；
- 只记元数据，不记口令 / 令牌 / 请求体中的敏感字段（`redact`）。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

_SECRET = re.compile(r"(password|passwd|token|secret|key|authorization)", re.IGNORECASE)
GENESIS = "0" * 64


def redact(d: Any) -> Any:
    if isinstance(d, Mapping):
        return {k: ("***" if _SECRET.search(str(k)) else redact(v)) for k, v in d.items()}
    if isinstance(d, list):
        return [redact(v) for v in d]
    return d


def _digest(prev: str, rec: Mapping[str, Any]) -> str:
    body = json.dumps(
        {k: v for k, v in rec.items() if k != "hash"},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256((prev + body).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq, self._prev = 0, GENESIS
        last = self._last_record()
        if last is not None:
            self._seq, self._prev = int(last["seq"]), str(last["hash"])

    def _files(self) -> list[Path]:
        return sorted(self.dir.glob("audit-*.jsonl"))

    def _last_record(self) -> dict[str, Any] | None:
        for f in reversed(self._files()):
            lines = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return dict(json.loads(lines[-1]))
        return None

    def record(
        self,
        actor: str,
        action: str,
        target: str = "",
        result: str = "ok",
        role: str = "",
        ip: str = "",
        **detail: Any,
    ) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            rec = {
                "seq": self._seq,
                "t": round(time.time(), 3),
                "actor": actor,
                "role": role,
                "ip": ip,
                "action": action,
                "target": target,
                "result": result,
                "detail": redact(detail),
                "prev": self._prev,
            }
            rec["hash"] = _digest(self._prev, rec)
            f = self.dir / f"audit-{time.strftime('%Y%m%d', time.localtime(rec['t']))}.jsonl"
            with f.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            self._prev = rec["hash"]
            return rec

    def records(self) -> Iterator[dict[str, Any]]:
        for f in self._files():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    yield json.loads(line)

    def verify(self) -> tuple[bool, str]:
        prev, seq = GENESIS, 0
        for rec in self.records():
            seq += 1
            if rec.get("seq") != seq:
                return False, f"第 {seq} 条序号不连续（{rec.get('seq')}）：有记录被删除或插入"
            if rec.get("prev") != prev:
                return False, f"第 {seq} 条的前序哈希不匹配"
            if _digest(prev, rec) != rec.get("hash"):
                return False, f"第 {seq} 条内容被修改"
            prev = rec["hash"]
        return True, f"{seq} 条记录完整"

    def export_csv(self, since: float = 0.0, until: float = float("inf"), actor: str = "") -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["seq", "time", "actor", "role", "ip", "action", "target", "result", "detail"])
        for r in self.records():
            if since <= r["t"] <= until and (not actor or r["actor"] == actor):
                w.writerow(
                    [
                        r["seq"],
                        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["t"])),
                        r["actor"],
                        r["role"],
                        r["ip"],
                        r["action"],
                        r["target"],
                        r["result"],
                        json.dumps(r["detail"], ensure_ascii=False),
                    ]
                )
        return buf.getvalue()
