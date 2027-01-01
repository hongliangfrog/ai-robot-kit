"""SLA 月报（企业待办 E8）：从遥测 / 服务事件算可用率、MTBF、MTTR、任务量、Top 故障。

输入：服务事件（`robot_logs/*.jsonl` 里 kind=service 的记录，或内存事件列表）。
- **可用率** = 1 − 故障时长 / 统计时长（故障时长 = 进入 fault 到离开 fault；计划维护窗口不计）；
- **MTBF** = 运行时长 / 故障次数；**MTTR** = 平均故障恢复时长；
- 任务：总数、成功率、按错误码分布；人工干预次数（急停、复位、取消、接管）；
输出 Markdown（给客户）与 CSV（给财务 / SLA 结算）。
"""

from __future__ import annotations

import csv
import io
import json
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SlaReport:
    start: float
    end: float
    fault_s: float = 0.0
    faults: int = 0
    repairs: list[float] = field(default_factory=list)
    tasks: int = 0
    succeeded: int = 0
    codes: dict[str, int] = field(default_factory=dict)
    interventions: int = 0
    maintenance_s: float = 0.0

    @property
    def period_s(self) -> float:
        return max(1.0, self.end - self.start - self.maintenance_s)

    @property
    def availability(self) -> float:
        return max(0.0, 1.0 - self.fault_s / self.period_s)

    @property
    def mtbf_h(self) -> float | None:
        return None if not self.faults else (self.period_s - self.fault_s) / 3600 / self.faults

    @property
    def mttr_min(self) -> float | None:
        return None if not self.repairs else sum(self.repairs) / len(self.repairs) / 60

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "availability": round(self.availability, 5),
            "mtbf_h": None if self.mtbf_h is None else round(self.mtbf_h, 2),
            "mttr_min": None if self.mttr_min is None else round(self.mttr_min, 1),
            "faults": self.faults,
            "tasks": self.tasks,
            "success_rate": round(self.succeeded / self.tasks, 4) if self.tasks else None,
            "interventions": self.interventions,
            "top_codes": sorted(self.codes.items(), key=lambda kv: -kv[1])[:10],
        }


def compute(
    events: Iterable[Mapping[str, Any]],
    start: float,
    end: float,
    maintenance: Sequence[tuple[float, float]] = (),
) -> SlaReport:
    rep = SlaReport(start, end)
    for a, b in maintenance:
        rep.maintenance_s += max(0.0, min(b, end) - max(a, start))
    fault_since: float | None = None

    def in_maint(t: float) -> bool:
        return any(a <= t <= b for a, b in maintenance)

    for ev in sorted(events, key=lambda e: float(e.get("t", 0))):
        t = float(ev.get("t", 0))
        if t < start or t > end:
            continue
        k = ev.get("kind") or ev.get("event")
        # 介入单独判断（不能放进 elif 链：急停本身是一次"进入故障"的状态事件，会被上面的分支先吃掉）
        if k in ("task_cancelling", "takeover") or (
            k == "state" and str(ev.get("reason", "")).startswith("estop")
        ):
            rep.interventions += 1
        if k == "state":
            if ev.get("new") == "fault" and fault_since is None and not in_maint(t):
                fault_since, rep.faults = t, rep.faults + 1
            elif ev.get("old") == "fault" and ev.get("new") != "fault" and fault_since is not None:
                rep.fault_s += t - fault_since
                rep.repairs.append(t - fault_since)
                fault_since = None
        elif k == "task_finished" and ev.get("status") in ("succeeded", "failed"):
            rep.tasks += 1
            if ev.get("status") == "succeeded":
                rep.succeeded += 1
            else:
                code = str((ev.get("explanation") or {}).get("code", "?"))
                rep.codes[code] = rep.codes.get(code, 0) + 1
    if fault_since is not None:
        rep.fault_s += end - fault_since
    return rep


def load_events(log_dir: str | Path, start: float, end: float) -> list[dict[str, Any]]:
    out = []
    for f in sorted(Path(log_dir).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kind") == "service":
                ev = {**r, "kind": r.get("event"), "t": r.get("t", r.get("wall_s", 0))}
                if start <= float(ev.get("t") or 0) <= end:
                    out.append(ev)
    return out


def markdown(rep: SlaReport, robot: str = "", site: str = "") -> str:
    d = rep.to_dict()
    fmt = "%Y-%m-%d"
    sr = "—" if d["success_rate"] is None else f"{d['success_rate'] * 100:.1f}%"
    lines = [
        f"# 服务报告：{robot} {site}".strip(),
        "",
        f"统计区间：{time.strftime(fmt, time.localtime(rep.start))} ~ {time.strftime(fmt, time.localtime(rep.end))}",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 可用率 | {d['availability'] * 100:.2f}% |",
        f"| 故障次数 | {d['faults']} |",
        f"| 平均无故障时间（MTBF） | {d['mtbf_h'] if d['mtbf_h'] is not None else '—'} 小时 |",
        f"| 平均恢复时间（MTTR） | {d['mttr_min'] if d['mttr_min'] is not None else '—'} 分钟 |",
        f"| 任务数 | {d['tasks']} |",
        f"| 任务成功率 | {sr} |",
        f"| 人工干预 | {d['interventions']} |",
        "",
        "## 失败原因 Top 10",
        "",
        "| 错误码 | 次数 |",
        "|---|---|",
    ]
    lines += [f"| {c} | {n} |" for c, n in d["top_codes"]]
    return "\n".join(lines) + "\n"


def csv_rows(reps: Mapping[str, SlaReport]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(
        [
            "robot",
            "start",
            "end",
            "availability",
            "faults",
            "mtbf_h",
            "mttr_min",
            "tasks",
            "success_rate",
            "interventions",
        ]
    )
    for robot, r in reps.items():
        d = r.to_dict()
        w.writerow(
            [
                robot,
                time.strftime("%Y-%m-%d", time.localtime(r.start)),
                time.strftime("%Y-%m-%d", time.localtime(r.end)),
                d["availability"],
                d["faults"],
                d["mtbf_h"],
                d["mttr_min"],
                d["tasks"],
                d["success_rate"],
                d["interventions"],
            ]
        )
    return buf.getvalue()
