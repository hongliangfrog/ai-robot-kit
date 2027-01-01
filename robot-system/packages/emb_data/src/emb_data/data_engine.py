"""数据引擎（差距 §2 学习与数据）：失败 / 接管 / 示教样本入库 → 去重 → 配平 → 版本化训练集清单。

顶级公司的核心竞争力是"数据飞轮"：机器人每一次失败、每一次人工接管都变成训练数据，
下一个版本的策略专门在这些情况上变好。仓库里已有录制（episode）、质检（quality）、防泄漏划分（splits）、
LeRobot 导出；缺的是把这些串起来的**样本库**：

- `ingest(sample)`：一条样本 = 来源（failure / takeover / demo / sim）、技能、错误码、场所、物体类别、
  数据目录（episode 或飞行记录）、时间、内容指纹；按指纹去重；
- `select(...)`：按技能 / 来源 / 时间过滤，**按（技能 × 错误码）配平**（长尾失败不被常见样本淹没），
  每类上限；返回训练集清单（`Manifest`，带版本号与内容哈希，可复现）；
- `stats()`：每类样本数，给"每周修前三类失败"的看板用。

样本库是一个 JSONL 索引文件（追加写，崩溃安全），数据本体留在原目录，不复制。
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

SOURCES = ("failure", "takeover", "demo", "sim", "trigger", "shadow")


@dataclass(frozen=True)
class Sample:
    source: str  # failure / takeover / demo / sim
    skill: str  # pick_object / place_on / navigate_to / ...
    path: str  # 数据目录（episode / 飞行记录）
    error_code: str = ""  # 失败 / 接管样本的错误码（E-MAN-002 …）
    site: str = ""  # 场所
    category: str = ""  # 物体类别
    stamp_s: float = -1.0  # < 0 = 未设置（入库时补当前时间）；0.0 是合法时间（仿真从 0 开始）
    fingerprint: str = ""  # 内容指纹（去重）；为空时按 path 计算
    tags: tuple[str, ...] = ()

    def key(self) -> str:
        return self.fingerprint or hashlib.sha1(self.path.encode("utf-8")).hexdigest()[:16]


@dataclass
class Manifest:
    version: str
    created_s: float
    samples: list[Sample]
    per_bucket: dict[str, int] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        h = hashlib.sha256()
        for s in sorted(self.samples, key=lambda s: s.key()):
            h.update(s.key().encode())
        return h.hexdigest()[:16]

    def save(self, path: str | Path) -> None:
        d = {
            "version": self.version,
            "created_s": self.created_s,
            "digest": self.digest,
            "per_bucket": self.per_bucket,
            "samples": [asdict(s) for s in self.samples],
        }
        Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


class DataEngine:
    def __init__(self, index_path: str | Path) -> None:
        self.index = Path(index_path)
        self._samples: dict[str, Sample] = {}
        if self.index.is_file():
            for line in self.index.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    d["tags"] = tuple(d.get("tags", ()))
                    s = Sample(**d)
                    self._samples[s.key()] = s
                except (ValueError, TypeError):
                    continue  # 半行（崩溃时写到一半）跳过

    def __len__(self) -> int:
        return len(self._samples)

    def ingest(self, s: Sample) -> bool:
        """入库；已存在（同指纹）返回 False。"""
        if s.source not in SOURCES:
            raise ValueError(f"未知来源 {s.source!r}，可选 {SOURCES}")
        k = s.key()
        if k in self._samples:
            return False
        # 只有"没给时间戳"（None / 未设置的默认值）才补当前时间；stamp_s = 0.0 是合法时间（仿真从 0 开始），
        # 旧实现用真值判断，把 t = 0 的样本改成了当前墙钟时间，排序时被当成"最新"
        s = (
            s
            if s.stamp_s is not None and s.stamp_s >= 0
            else Sample(**{**asdict(s), "stamp_s": time.time(), "tags": s.tags})
        )
        self._samples[k] = s
        self.index.parent.mkdir(parents=True, exist_ok=True)
        with self.index.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
        return True

    def ingest_flight_records(self, records: Iterable[object], site: str = "") -> int:
        """把飞行记录（emb_apps.flight_recorder.FlightRecord）作为失败样本入库。返回新增条数。"""
        n = 0
        for r in records:
            meta = getattr(r, "meta", {}) or {}
            steps = meta.get("steps") or []
            skill = str(steps[-1][0]) if steps else str(meta.get("reason", "")).split(":", 1)[0]
            code = str((meta.get("explanation") or {}).get("code", ""))
            n += self.ingest(
                Sample(
                    "failure",
                    skill,
                    str(getattr(r, "path", "")),
                    code,
                    site,
                    stamp_s=float(meta["sim_time_s"])
                    if meta.get("sim_time_s") is not None
                    else time.time(),
                )
            )
        return n

    def samples(self) -> list[Sample]:
        return list(self._samples.values())

    def stats(self) -> list[tuple[str, int]]:
        cnt: dict[str, int] = {}
        for s in self._samples.values():
            b = f"{s.skill}|{s.error_code or s.source}"
            cnt[b] = cnt.get(b, 0) + 1
        return sorted(cnt.items(), key=lambda kv: -kv[1])

    def select(
        self,
        skills: Sequence[str] = (),
        sources: Sequence[str] = (),
        since_s: float = 0.0,
        per_bucket_cap: int = 200,
        version: str = "",
    ) -> Manifest:
        """过滤 + 按（技能 × 错误码 / 来源）配平，每桶最多 `per_bucket_cap` 条（取最新的）。"""
        pool = [
            s
            for s in self._samples.values()
            if (not skills or s.skill in skills)
            and (not sources or s.source in sources)
            and s.stamp_s >= since_s
        ]
        buckets: dict[str, list[Sample]] = {}
        for s in pool:
            buckets.setdefault(f"{s.skill}|{s.error_code or s.source}", []).append(s)
        chosen: list[Sample] = []
        per: dict[str, int] = {}
        for b, lst in sorted(buckets.items()):
            lst = sorted(lst, key=lambda s: -s.stamp_s)[:per_bucket_cap]
            chosen += lst
            per[b] = len(lst)
        return Manifest(version or time.strftime("ds_%Y%m%d_%H%M%S"), time.time(), chosen, per)
