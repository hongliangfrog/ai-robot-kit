"""数据集注册表与数据集卡（数据闭环 F4 / F8）。

数据集 = 一份清单（`data_engine.Manifest`：样本列表 + 内容哈希）。注册表记录：
- 版本号、digest、父版本（血缘：v3 = v2 + 本周失败样本）、创建者、说明、创建时间；
- 统计卡：按来源 / 技能 / 错误码 / 场所 / 物体类别的计数，时间范围；
- 被哪些策略版本用过（训练卡回写 `used_by`）。

`dataset_card(version)` 生成 Markdown 数据集卡（覆盖、偏差、已知缺口、许可 / 隐私说明）。
存储：`<root>/datasets/<version>.json` + `<root>/datasets/index.json`。
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from emb_data.data_engine import Manifest, Sample

_VER = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")


@dataclass
class DatasetEntry:
    version: str
    digest: str
    n: int
    parent: str = ""
    creator: str = ""
    note: str = ""
    created_s: float = field(default_factory=time.time)
    stats: dict[str, dict[str, int]] = field(default_factory=dict)
    used_by: list[str] = field(default_factory=list)


def manifest_stats(samples: list[Sample]) -> dict[str, dict[str, int]]:
    def c(key: str) -> dict[str, int]:
        return dict(Counter(str(getattr(s, key) or "-") for s in samples).most_common())

    return {
        "source": c("source"),
        "skill": c("skill"),
        "error_code": c("error_code"),
        "site": c("site"),
        "category": c("category"),
    }


class DatasetRegistry:
    def __init__(self, root: str | Path) -> None:
        self.dir = Path(root) / "datasets"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.entries: dict[str, DatasetEntry] = {}
        if self.index_path.is_file():
            for k, v in json.loads(self.index_path.read_text(encoding="utf-8")).items():
                self.entries[k] = DatasetEntry(**v)

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {k: asdict(v) for k, v in self.entries.items()}, ensure_ascii=False, indent=1
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self.index_path)

    def register(
        self, m: Manifest, parent: str = "", creator: str = "", note: str = ""
    ) -> DatasetEntry:
        if not _VER.match(m.version):
            raise ValueError(f"数据集版本号不合法：{m.version!r}")
        if m.version in self.entries:
            if self.entries[m.version].digest != m.digest:
                raise ValueError(f"版本 {m.version} 已存在且内容不同（版本号不可复用）")
            return self.entries[m.version]
        if parent and parent not in self.entries:
            raise KeyError(f"父版本 {parent} 不存在")
        m.save(self.dir / f"{m.version}.json")
        e = DatasetEntry(
            m.version,
            m.digest,
            len(m.samples),
            parent,
            creator,
            note,
            time.time(),
            manifest_stats(m.samples),
        )
        self.entries[m.version] = e
        self._save()
        return e

    def load(self, version: str) -> Manifest:
        if not _VER.match(version):
            raise ValueError("版本号不合法")
        d = json.loads((self.dir / f"{version}.json").read_text(encoding="utf-8"))
        samples = [Sample(**{**s, "tags": tuple(s.get("tags", ()))}) for s in d["samples"]]
        m = Manifest(d["version"], float(d["created_s"]), samples, dict(d.get("per_bucket", {})))
        if m.digest != d.get("digest", m.digest):
            raise ValueError(f"数据集 {version} 内容与记录的 digest 不一致（被改过）")
        return m

    def mark_used(self, version: str, policy_version: str) -> None:
        e = self.entries[version]
        if policy_version not in e.used_by:
            e.used_by.append(policy_version)
            self._save()

    def lineage(self, version: str) -> list[str]:
        out, v = [], version
        while v:
            out.append(v)
            v = self.entries[v].parent if v in self.entries else ""
            if v in out:
                break
        return out

    def diff(self, a: str, b: str) -> dict[str, Any]:
        ma, mb = self.load(a), self.load(b)
        ka, kb = {s.key() for s in ma.samples}, {s.key() for s in mb.samples}
        return {"added": len(kb - ka), "removed": len(ka - kb), "kept": len(ka & kb)}

    def dataset_card(self, version: str) -> str:
        e = self.entries[version]
        lines = [
            f"# 数据集卡：{e.version}",
            "",
            f"- digest：`{e.digest}`；样本 {e.n} 条；父版本：{e.parent or '—'}；创建者：{e.creator or '—'}",
            f"- 创建时间：{time.strftime('%Y-%m-%d %H:%M', time.localtime(e.created_s))}",
            f"- 说明：{e.note or '—'}",
            f"- 用于策略：{', '.join(e.used_by) or '—'}",
            "",
        ]
        for k, title in (
            ("source", "来源"),
            ("skill", "技能"),
            ("error_code", "错误码"),
            ("site", "场所"),
            ("category", "物体类别"),
        ):
            st = e.stats.get(k, {})
            if not st:
                continue
            lines += [f"## {title}", "", "| 值 | 数量 | 占比 |", "|---|---|---|"]
            tot = sum(st.values()) or 1
            lines += [f"| {v} | {n} | {n / tot:.0%} |" for v, n in st.items()]
            lines.append("")
        gaps = [k for k, n in e.stats.get("source", {}).items() if n < 10]
        lines += [
            "## 已知缺口与偏差",
            "",
            f"- 样本少于 10 条的来源：{', '.join(gaps) or '无'}",
            "- 成功样本为抽样（默认 5%），成功率统计不能直接代表线上表现",
            "",
            "## 隐私",
            "",
            "- 隐私区 / 隐私模式下的片段不含图像；上传前已脱敏",
            "- 用户删除个人数据后，下一版本数据集不再包含相关样本",
            "",
        ]
        return "\n".join(lines)
