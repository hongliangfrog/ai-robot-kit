"""例行任务（能力盘点 §不具备 7：不能设置"每天 18:00 收拾餐桌"）。

- 规则：`{id, instruction, at: "18:00", days: [mon..sun] | "daily" | "weekdays" | "weekends", enabled}`；
  或 `every_min: 90`（间隔，给巡检类任务）；
- 触发：`due(now)` 返回到点的规则；每条规则每个时间槽只触发一次（持久化 `last_fired`，重启不重复）；
- 错过（关机 / 故障 / 急停期间到点）：`catch_up_min` 内补做，超过则跳过并记事件（不在半夜补收拾）；
- 静默时段 `quiet_hours: ["22:30", "07:00"]`：期间不触发任何例行任务；
- 持久化 JSON（原子写）。服务的工作线程每 30 s 调一次 `due()`，到点 → `service.submit(instruction)`。

纯逻辑 + 本地时间（`datetime`，时区由系统设置），可注入时钟做测试。
"""

from __future__ import annotations

import datetime as dt
import json
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_ALIASES = {"daily": DAYS, "weekdays": DAYS[:5], "weekends": DAYS[5:]}


def _hm(s: str) -> dt.time:
    h, m = s.strip().split(":")
    t = dt.time(int(h), int(m))
    return t


@dataclass
class Routine:
    id: str
    instruction: str
    at: str = ""  # "HH:MM"（与 every_min 二选一）
    days: tuple[str, ...] = DAYS
    every_min: int = 0
    enabled: bool = True
    owner: str = ""
    last_fired: str = ""  # ISO 时间（最近一次触发的时间槽）

    def validate(self) -> None:
        if not self.instruction.strip():
            raise ValueError("instruction 为空")
        if bool(self.at) == bool(self.every_min):
            raise ValueError("at 与 every_min 必须且只能设置一个")
        if self.at:
            _hm(self.at)
        if self.every_min and not (5 <= self.every_min <= 24 * 60):
            raise ValueError("every_min 应在 5 ~ 1440")
        bad = set(self.days) - set(DAYS)
        if bad:
            raise ValueError(f"未知星期 {sorted(bad)}")

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Routine:
        days: Any = d.get("days", "daily")
        if isinstance(days, str):
            days = _ALIASES.get(days, (days,))
        r = Routine(
            str(d.get("id") or uuid.uuid4().hex[:8]),
            str(d.get("instruction", "")),
            str(d.get("at", "")),
            tuple(str(x) for x in days),
            int(d.get("every_min", 0)),
            bool(d.get("enabled", True)),
            str(d.get("owner", "")),
            str(d.get("last_fired", "")),
        )
        r.validate()
        return r

    def slot(self, now: dt.datetime) -> dt.datetime | None:
        """`now` 之前（含）最近的一个应触发时间槽。"""
        if self.every_min:
            midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
            k = int((now - midnight).total_seconds() // (self.every_min * 60))
            s = midnight + dt.timedelta(minutes=k * self.every_min)
            return s if DAYS[s.weekday()] in self.days else None
        t = _hm(self.at)
        for back in range(0, 8):
            day = (now - dt.timedelta(days=back)).date()
            s = dt.datetime.combine(day, t, tzinfo=now.tzinfo)
            if s <= now and DAYS[s.weekday()] in self.days:
                return s
        return None


@dataclass
class Scheduler:
    path: Path | None = None
    routines: dict[str, Routine] = field(default_factory=dict)
    catch_up_min: float = 30.0
    quiet_hours: tuple[str, str] | None = None
    clock: Callable[[], dt.datetime] = field(default=lambda: dt.datetime.now().astimezone())
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (id, 槽)：错过太久而跳过

    @staticmethod
    def load(path: str | Path, **kw: Any) -> Scheduler:
        p = Path(path)
        s = Scheduler(p, **kw)
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            for r in d.get("routines", []):
                rr = Routine.from_dict(r)
                s.routines[rr.id] = rr
            q = d.get("quiet_hours")
            if q:
                s.quiet_hours = (str(q[0]), str(q[1]))
        return s

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        body = {
            "routines": [dict(asdict(r), days=list(r.days)) for r in self.routines.values()],
            "quiet_hours": list(self.quiet_hours) if self.quiet_hours else None,
        }
        tmp.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, d: Mapping[str, Any]) -> Routine:
        r = Routine.from_dict(d)
        # 新规则从"现在"开始算，不补做过去的时间槽
        s = r.slot(self.clock())
        r.last_fired = s.isoformat() if s else ""
        self.routines[r.id] = r
        self.save()
        return r

    def remove(self, rid: str) -> bool:
        ok = self.routines.pop(rid, None) is not None
        if ok:
            self.save()
        return ok

    def set_enabled(self, rid: str, enabled: bool) -> Routine:
        r = self.routines[rid]
        r.enabled = bool(enabled)
        self.save()
        return r

    def _quiet(self, now: dt.datetime) -> bool:
        if not self.quiet_hours:
            return False
        a, b = (_hm(x) for x in self.quiet_hours)
        t = now.time()
        return (a <= t < b) if a < b else (t >= a or t < b)

    def due(self) -> list[Routine]:
        """到点的规则（并标记已触发）。"""
        now = self.clock()
        out: list[Routine] = []
        changed = False
        for r in self.routines.values():
            if not r.enabled:
                continue
            s = r.slot(now)
            if s is None or (r.last_fired and dt.datetime.fromisoformat(r.last_fired) >= s):
                continue
            r.last_fired = s.isoformat()
            changed = True
            late_min = (now - s).total_seconds() / 60
            if late_min > self.catch_up_min or self._quiet(now):
                self.skipped.append((r.id, s.isoformat()))
                continue
            out.append(r)
        if changed:
            self.save()
        return out

    def next_runs(self, horizon_h: float = 24.0) -> list[tuple[str, str]]:
        """未来 horizon 小时内的触发时间（控制台展示用）。"""
        now = self.clock()
        out: list[tuple[str, str]] = []
        for r in self.routines.values():
            if not r.enabled:
                continue
            t = now
            for _ in range(96):
                t = t + dt.timedelta(minutes=15)
                if (t - now).total_seconds() > horizon_h * 3600:
                    break
                s = r.slot(t)
                if s is not None and s > now and (not out or out[-1] != (r.id, s.isoformat())):
                    if (r.id, s.isoformat()) not in out:
                        out.append((r.id, s.isoformat()))
        return sorted(out, key=lambda x: x[1])

    def to_list(self) -> list[dict[str, Any]]:
        return [dict(asdict(r), days=list(r.days)) for r in self.routines.values()]


def parse_days(spec: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(spec, str):
        return tuple(_ALIASES.get(spec, (spec,)))
    return tuple(spec)
