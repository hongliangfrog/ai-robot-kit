"""数据湖索引（数据闭环 D4）：片段元数据 + 标签 + 嵌入向量，SQLite（标准库），可查询。

表：
- `clips(digest PK, path, robot_id, site, version, rule, priority, t_event, skill, error_code, outcome,
         label_source, label_conf, created)`
- `tags(digest, tag)`：物体类别、场景、光照……
- `embeddings(digest PK, dim, vec BLOB)`：float32 向量（挖掘用的相似检索）

查询：`query(where={...}, tags=[...], since=..., limit=...)`，只拼参数化 SQL（字段名白名单），不接受原始 SQL。
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

FIELDS = (
    "path",
    "robot_id",
    "site",
    "version",
    "rule",
    "priority",
    "t_event",
    "skill",
    "error_code",
    "outcome",
    "label_source",
    "label_conf",
    "created",
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (digest TEXT PRIMARY KEY, path TEXT, robot_id TEXT, site TEXT, version TEXT,
  rule TEXT, priority INTEGER, t_event REAL, skill TEXT, error_code TEXT, outcome TEXT,
  label_source TEXT, label_conf REAL, created REAL);
CREATE TABLE IF NOT EXISTS tags (digest TEXT, tag TEXT, PRIMARY KEY (digest, tag));
CREATE TABLE IF NOT EXISTS embeddings (digest TEXT PRIMARY KEY, dim INTEGER, vec BLOB);
CREATE INDEX IF NOT EXISTS i_clips_code ON clips(error_code);
CREATE INDEX IF NOT EXISTS i_clips_skill ON clips(skill);
CREATE INDEX IF NOT EXISTS i_tags_tag ON tags(tag);
"""


class Catalog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def upsert(self, digest: str, **fields: Any) -> None:
        bad = set(fields) - set(FIELDS)
        if bad:
            raise ValueError(f"未知字段 {sorted(bad)}")
        fields.setdefault("created", time.time())
        cur = self.db.execute("SELECT 1 FROM clips WHERE digest = ?", (digest,)).fetchone()
        if cur:
            if fields:
                sets = ", ".join(f"{k} = ?" for k in fields)
                self.db.execute(
                    f"UPDATE clips SET {sets} WHERE digest = ?", (*fields.values(), digest)
                )
        else:
            cols = ", ".join(["digest", *fields])
            qs = ", ".join("?" for _ in range(len(fields) + 1))
            self.db.execute(f"INSERT INTO clips ({cols}) VALUES ({qs})", (digest, *fields.values()))
        self.db.commit()

    def add_tags(self, digest: str, tags: Iterable[str]) -> None:
        self.db.executemany(
            "INSERT OR IGNORE INTO tags VALUES (?, ?)", [(digest, str(t)) for t in tags]
        )
        self.db.commit()

    def set_embedding(self, digest: str, vec: Sequence[float]) -> None:
        v = np.asarray(vec, np.float32)
        self.db.execute(
            "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)", (digest, int(v.size), v.tobytes())
        )
        self.db.commit()

    def embeddings(self, digests: Sequence[str] | None = None) -> tuple[list[str], np.ndarray]:
        rows = self.db.execute("SELECT digest, dim, vec FROM embeddings").fetchall()
        if digests is not None:
            keep = set(digests)
            rows = [r for r in rows if r[0] in keep]
        if not rows:
            return [], np.zeros((0, 0), np.float32)
        return [r[0] for r in rows], np.stack([np.frombuffer(r[2], np.float32) for r in rows])

    def get(self, digest: str) -> dict[str, Any] | None:
        r = self.db.execute(
            f"SELECT digest, {', '.join(FIELDS)} FROM clips WHERE digest = ?", (digest,)
        ).fetchone()
        if r is None:
            return None
        d = dict(zip(("digest", *FIELDS), r))
        d["tags"] = [
            t for (t,) in self.db.execute("SELECT tag FROM tags WHERE digest = ?", (digest,))
        ]
        return d

    def query(
        self,
        where: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
        since: float = 0.0,
        limit: int = 1000,
        order: str = "-t_event",
    ) -> list[dict[str, Any]]:
        conds, args = ["t_event >= ?"], [float(since)]
        for k, v in dict(where or {}).items():
            if k not in FIELDS:
                raise ValueError(f"未知字段 {k}")
            if isinstance(v, (list, tuple, set)):
                conds.append(f"{k} IN ({', '.join('?' for _ in v)})")
                args += list(v)
            else:
                conds.append(f"{k} = ?")
                args.append(v)
        for t in tags:
            conds.append("digest IN (SELECT digest FROM tags WHERE tag = ?)")
            args.append(str(t))
        col = order.lstrip("-")
        if col not in FIELDS:
            raise ValueError(f"不能按 {col} 排序")
        direction = "DESC" if order.startswith("-") else "ASC"
        sql = (
            f"SELECT digest, {', '.join(FIELDS)} FROM clips WHERE {' AND '.join(conds)} "
            f"ORDER BY {col} {direction} LIMIT ?"
        )
        rows = self.db.execute(sql, (*args, int(limit))).fetchall()
        return [dict(zip(("digest", *FIELDS), r)) for r in rows]

    def counts(self, by: str = "error_code") -> list[tuple[str, int]]:
        if by not in FIELDS:
            raise ValueError(f"未知字段 {by}")
        return [
            (str(k), int(n))
            for k, n in self.db.execute(
                f"SELECT {by}, COUNT(*) FROM clips GROUP BY {by} ORDER BY COUNT(*) DESC"
            )
        ]

    def ingest_clip_dir(self, clip_dir: str | Path, digest: str | None = None) -> str:
        """片段目录（`ring_buffer.dump` 生成）→ 索引。digest 默认取目录名末段。"""
        p = Path(clip_dir)
        d = json.loads((p / "clip.json").read_text(encoding="utf-8"))
        m = d.get("meta", {})
        ev = m.get("event", {})
        ex = ev.get("explanation") or {}
        dg = digest or p.name.rsplit("_", 1)[-1]
        self.upsert(
            dg,
            path=str(p),
            robot_id=str(m.get("robot_id", "")),
            version=str(m.get("version", "")),
            rule=str(m.get("rule", "")),
            priority=int(m.get("priority", 1)),
            t_event=float(m.get("t_event", 0.0)),
            error_code=str(ex.get("code", "")),
            skill=str(ev.get("skill") or str(ev.get("reason", "")).split(":", 1)[0]),
            outcome=str(ev.get("status", "")),
        )
        return dg
