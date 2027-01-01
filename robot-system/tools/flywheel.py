#!/usr/bin/env python3
"""数据闭环命令行（docs/history/data-flywheel-plan.md）：入库 → 自动标注 → 审核 → 挖掘 → 发布数据集 → 周报。

    python tools/flywheel.py ingest  --clips $EMB_DATA_DIR/clips            # 片段目录 → 数据湖索引（+ 自动标注）
    python tools/flywheel.py review  --reviewer alice                       # 领一条待审核（打印）
    python tools/flywheel.py vote    --digest ab12 --reviewer alice --outcome failed --code E-MAN-002
    python tools/flywheel.py mine    --dims skill,site --min 20              # 覆盖缺口 → 采集任务单
    python tools/flywheel.py release --name pick_v4 --skills pick_object    # 难例优先配平 → 数据集清单 + 血缘
    python tools/flywheel.py report  --days 7 --out outputs/flywheel_weekly.md
    python tools/flywheel.py affected --clips ab12,cd34                      # 删除数据时影响了哪些数据集 / 模型

数据位置：`$EMB_DATA_DIR/lake/`（catalog.sqlite、review.jsonl、lineage.jsonl、datasets/）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))


def _lake(a: argparse.Namespace) -> Path:
    p = Path(a.lake or Path(os.environ.get("EMB_DATA_DIR", ROOT / "outputs")) / "lake")
    p.mkdir(parents=True, exist_ok=True)
    return p


def cmd_ingest(a: argparse.Namespace) -> int:
    from emb_data.autolabel import label_events
    from emb_data.catalog import Catalog
    from emb_data.review import ReviewQueue

    lake = _lake(a)
    cat = Catalog(lake / "catalog.sqlite")
    rq = ReviewQueue(lake / "review.jsonl")
    n = queued = 0
    for d in sorted(Path(a.clips).glob("*")):
        if not (d / "clip.json").is_file():
            continue
        dg = cat.ingest_clip_dir(d)
        body = json.loads((d / "clip.json").read_text(encoding="utf-8"))
        events = [v for _, v in body.get("data", {}).get("events", [])] or [
            body["meta"].get("event", {})
        ]
        joints = body.get("data", {}).get("joints", [])
        lab = label_events(events, joints)
        cat.upsert(
            dg,
            outcome=lab.outcome,
            label_source=lab.source,
            label_conf=lab.confidence,
            error_code=lab.error_code or cat.get(dg)["error_code"],
        )  # type: ignore[index]
        if lab.confidence < a.review_below:
            rq.enqueue(dg, lab.to_dict(), f"置信度 {lab.confidence:.2f}")
            queued += 1
        n += 1
    print(f"入库 {n} 个片段，{queued} 个进入人工审核")
    return 0


def cmd_review(a: argparse.Namespace) -> int:
    from emb_data.catalog import Catalog
    from emb_data.review import ReviewQueue

    lake = _lake(a)
    it = ReviewQueue(lake / "review.jsonl").next_for(a.reviewer)
    if it is None:
        print("没有待审核的片段")
        return 0
    clip = Catalog(lake / "catalog.sqlite").get(it.digest)
    print(
        json.dumps(
            {
                "digest": it.digest,
                "reason": it.reason,
                "state": it.state,
                "proposed": it.proposed,
                "clip": clip,
            },
            ensure_ascii=False,
            indent=1,
            default=str,
        )
    )
    return 0


def cmd_vote(a: argparse.Namespace) -> int:
    from emb_data.catalog import Catalog
    from emb_data.review import ReviewQueue

    lake = _lake(a)
    it = ReviewQueue(lake / "review.jsonl").submit(
        a.digest, a.reviewer, {"outcome": a.outcome, "error_code": a.code}
    )
    if it.state == "done" and it.final:
        Catalog(lake / "catalog.sqlite").upsert(
            a.digest,
            outcome=it.final["outcome"],
            error_code=it.final.get("error_code", ""),
            label_source="human",
            label_conf=1.0,
        )
    print(f"{a.digest}：{it.state}")
    return 0


def cmd_mine(a: argparse.Namespace) -> int:
    from emb_data.catalog import Catalog
    from emb_data.mining import collection_tasks, coverage_gaps

    rows = Catalog(_lake(a) / "catalog.sqlite").query(limit=100000)
    dims = [d for d in a.dims.split(",") if d]
    gaps = coverage_gaps(rows, dims, a.min)
    for t in collection_tasks(gaps, dims, a.max_tasks):
        print(t["text"])
    return 0


def cmd_release(a: argparse.Namespace) -> int:
    from emb_data.catalog import Catalog
    from emb_data.lineage import Lineage
    from emb_data.mining import select_for_training

    lake = _lake(a)
    cat = Catalog(lake / "catalog.sqlite")
    where = {"skill": a.skills.split(",")} if a.skills else {}
    rows = cat.query(
        where=where, since=time.time() - a.days * 86400 if a.days else 0.0, limit=1000000
    )
    chosen = select_for_training(rows, a.per_bucket, a.replay, seed=a.seed)
    import hashlib

    digest = hashlib.sha256("\n".join(sorted(chosen)).encode()).hexdigest()[:16]
    manifest = {
        "name": a.name,
        "digest": digest,
        "created": time.time(),
        "clips": sorted(chosen),
        "paths": {r["digest"]: r["path"] for r in rows if r["digest"] in set(chosen)},
        "query": {
            "skills": a.skills,
            "days": a.days,
            "per_bucket": a.per_bucket,
            "replay": a.replay,
        },
    }
    out = lake / "datasets" / f"{a.name}@{digest}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    Lineage(lake / "lineage.jsonl").register_dataset(f"{a.name}@{digest}", chosen)
    print(f"数据集 {out}（{len(chosen)} 个片段，摘要 {digest}）")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    from emb_data.catalog import Catalog
    from emb_data.review import ReviewQueue

    lake = _lake(a)
    cat = Catalog(lake / "catalog.sqlite")
    since = time.time() - a.days * 86400
    rows = cat.query(since=since, limit=1000000)
    fails: dict[str, int] = {}
    for r in rows:
        if r.get("outcome") == "failed":
            k = f"{r.get('skill') or '?'} / {r.get('error_code') or '?'}"
            fails[k] = fails.get(k, 0) + 1
    rq = ReviewQueue(lake / "review.jsonl").stats()
    lines = [
        f"# 数据闭环周报（最近 {a.days} 天）",
        "",
        f"- 新片段：{len(rows)}",
        f"- 失败片段：{sum(fails.values())}",
        f"- 审核队列：{rq}",
        "",
        "## 失败 Top 10（技能 / 错误码）",
        "",
        "| 类别 | 次数 |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in sorted(fails.items(), key=lambda kv: -kv[1])[:10]]
    lines += ["", "## 按触发规则", "", "| 规则 | 片段数 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in cat.counts("rule")]
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def cmd_affected(a: argparse.Namespace) -> int:
    from emb_data.lineage import Lineage, affected_by_deletion

    print(
        json.dumps(
            affected_by_deletion(Lineage(_lake(a) / "lineage.jsonl"), a.clips.split(",")),
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lake", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("--clips", required=True)
    p.add_argument("--review-below", type=float, default=0.7)
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("review")
    p.add_argument("--reviewer", required=True)
    p.set_defaults(func=cmd_review)
    p = sub.add_parser("vote")
    p.add_argument("--digest", required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument(
        "--outcome", required=True, choices=["succeeded", "failed", "cancelled", "unknown"]
    )
    p.add_argument("--code", default="")
    p.set_defaults(func=cmd_vote)
    p = sub.add_parser("mine")
    p.add_argument("--dims", default="skill,site")
    p.add_argument("--min", type=int, default=20)
    p.add_argument("--max-tasks", type=int, default=20)
    p.set_defaults(func=cmd_mine)
    p = sub.add_parser("release")
    p.add_argument("--name", required=True)
    p.add_argument("--skills", default="")
    p.add_argument("--days", type=float, default=0.0)
    p.add_argument("--per-bucket", type=int, default=200)
    p.add_argument("--replay", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_release)
    p = sub.add_parser("report")
    p.add_argument("--days", type=float, default=7.0)
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("affected")
    p.add_argument("--clips", required=True)
    p.set_defaults(func=cmd_affected)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
