"""人工审核队列（数据闭环 D7）：只把不确定的样本送给人，双人一致性，标注规范版本化。

- `enqueue(digest, proposed, reason)`：自动标注置信度低 / 矛盾 / 新错误码 → 入队；
- `next_for(reviewer)`：领取下一条（同一人不重复审同一条，同一条最多同时两人）；
- `submit(digest, reviewer, label)`：提交；达到 `required` 份时判定：一致 → 定稿；不一致 → 标记冲突，给第三人仲裁；
- 每条记录带 `guideline_version`（标注规范版本），规范升级后可以筛出按旧规范标的数据重审；
- 持久化 JSONL（追加写），重启后重放恢复状态。
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Item:
    digest: str
    proposed: dict[str, Any]
    reason: str
    guideline_version: str
    votes: dict[str, dict[str, Any]] = field(default_factory=dict)
    assigned: dict[str, float] = field(default_factory=dict)
    final: dict[str, Any] | None = None
    state: str = "open"  # open / conflict / done


class ReviewQueue:
    def __init__(
        self,
        path: str | Path,
        guideline_version: str = "v1",
        required: int = 2,
        lease_s: float = 1800.0,
        keys: tuple[str, ...] = ("outcome", "error_code"),
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.guideline = guideline_version
        self.required = int(required)
        self.lease_s = float(lease_s)
        self.keys = keys
        self.items: dict[str, Item] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    self._apply(json.loads(line), persist=False)
                except (ValueError, KeyError):
                    continue

    def _log(self, rec: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _apply(self, rec: Mapping[str, Any], persist: bool = True) -> None:
        op = rec["op"]
        if op == "enqueue":
            if rec["digest"] not in self.items:
                self.items[rec["digest"]] = Item(
                    rec["digest"], dict(rec["proposed"]), rec["reason"], rec["guideline"]
                )
        elif op == "vote":
            it = self.items[rec["digest"]]
            it.votes[rec["reviewer"]] = dict(rec["label"])
            it.assigned.pop(rec["reviewer"], None)
            self._decide(it)
        if persist:
            self._log(dict(rec))

    def _decide(self, it: Item) -> None:
        if len(it.votes) < self.required:
            return
        sig = {
            json.dumps({k: v.get(k) for k in self.keys}, sort_keys=True) for v in it.votes.values()
        }
        if len(sig) == 1:
            it.final, it.state = next(iter(it.votes.values())), "done"
        elif len(it.votes) >= self.required + 1:
            # 仲裁：多数票
            counts: dict[str, int] = {}
            for v in it.votes.values():
                s = json.dumps({k: v.get(k) for k in self.keys}, sort_keys=True)
                counts[s] = counts.get(s, 0) + 1
            best, n = max(counts.items(), key=lambda kv: kv[1])
            if n > len(it.votes) / 2:
                it.final = next(
                    v
                    for v in it.votes.values()
                    if json.dumps({k: v.get(k) for k in self.keys}, sort_keys=True) == best
                )
                it.state = "done"
            else:
                it.state = "conflict"
        else:
            it.state = "conflict"

    def enqueue(self, digest: str, proposed: Mapping[str, Any], reason: str) -> None:
        self._apply(
            {
                "op": "enqueue",
                "digest": digest,
                "proposed": dict(proposed),
                "reason": reason,
                "guideline": self.guideline,
                "t": time.time(),
            }
        )

    def next_for(self, reviewer: str) -> Item | None:
        now = time.time()
        for it in sorted(self.items.values(), key=lambda i: (i.state != "conflict", i.digest)):
            if it.state == "done" or reviewer in it.votes:
                continue
            active = {r: t for r, t in it.assigned.items() if now - t < self.lease_s}
            it.assigned = active
            need = self.required + (1 if it.state == "conflict" else 0) - len(it.votes)
            if len(active) >= need and reviewer not in active:
                continue
            it.assigned[reviewer] = now
            return it
        return None

    def submit(self, digest: str, reviewer: str, label: Mapping[str, Any]) -> Item:
        if digest not in self.items:
            raise KeyError(digest)
        it = self.items[digest]
        if it.state == "done":
            raise ValueError("已经定稿")
        self._apply(
            {
                "op": "vote",
                "digest": digest,
                "reviewer": reviewer,
                "label": dict(label),
                "t": time.time(),
            }
        )
        return self.items[digest]

    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for it in self.items.values():
            out[it.state] = out.get(it.state, 0) + 1
        return out

    def outdated(self, current_version: str) -> list[str]:
        return [d for d, it in self.items.items() if it.guideline_version != current_version]
