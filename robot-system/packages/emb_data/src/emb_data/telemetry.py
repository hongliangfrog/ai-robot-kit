"""任务遥测（ADR-0021，升级方案 0.4）：结构化事件流，任意一次失败都能事后回看"发生了什么、为什么"。

事件（每行一个 JSON，按时间排序）::

    {"t": 12.34, "wall": 1727430000.1, "kind": "skill", "name": "pick", "status": "failed", "reason": "grasp_missed", ...}

`kind` 取值：
- `mission`：指令、计划、最终结果、中断；
- `skill`：每个技能的开始 / 结束（状态、原因、用时、关键指标，如导航终点误差、选用的手臂）；
- `recovery`：恢复动作（重新感知、重定位、回充、掉落检测）；
- `pose`：定位估计（按 `pose_period_s` 降采样），仿真中附带真值便于算误差；
- `perception`：每次感知的检测结果（类别、分数、地图坐标）；
- `safety`：安全链 / 底盘安全的钳制与急停计数变化；
- `battery`：电量。

后端：默认 JSONL（只用标准库，随处可读）；`TelemetryWriter.to_mcap()` 在装了 `mcap` 时转成 MCAP，
可直接拖进 Foxglove 查看（每种 kind 一个 topic）。事件流也是数据飞轮的入口：失败的任务整段回传、分类统计。
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _clean(v: Any) -> Any:
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, np.floating):
        return _clean(float(v))
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, Mapping):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


class TelemetryWriter:
    """追加写 JSONL 事件；线程不安全（每个任务进程一个写入器）。"""

    def __init__(
        self, path: str | Path, clock_now: Callable[[], float], pose_period_s: float = 0.5
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a", encoding="utf-8")
        self._now = clock_now
        self._pose_period = float(pose_period_s)
        self._last_pose_t = -math.inf
        self.counts: Counter[str] = Counter()

    def emit(self, kind: str, **fields: Any) -> None:
        ev = {
            "t": round(float(self._now()), 4),
            "wall": round(time.time(), 3),
            "kind": kind,
            **_clean(fields),
        }
        self._f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        self.counts[kind] += 1

    def pose(self, x_m: float, y_m: float, yaw_rad: float, **extra: Any) -> None:
        """定位估计（降采样）。"""
        t = float(self._now())
        if t - self._last_pose_t < self._pose_period:
            return
        self._last_pose_t = t
        self.emit("pose", x=round(x_m, 4), y=round(y_m, 4), yaw=round(yaw_rad, 4), **extra)

    def flush(self) -> None:
        self._f.flush()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> TelemetryWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------------- 导出

    def to_mcap(self, out: str | Path | None = None) -> Path:
        """JSONL → MCAP（每种 kind 一个 topic，JSON 编码）。需要 `mcap`（`uv sync --extra mcap`）。"""
        from mcap.writer import Writer  # 可选依赖

        self.flush()
        dst = Path(out) if out else self.path.with_suffix(".mcap")
        with dst.open("wb") as f:
            w = Writer(f)
            w.start()
            schema = w.register_schema("emb.Telemetry", "jsonschema", b'{"type": "object"}')
            channels: dict[str, int] = {}
            for ev in read_events(self.path):
                kind = str(ev.get("kind", "event"))
                if kind not in channels:
                    channels[kind] = w.register_channel(f"/telemetry/{kind}", "json", schema)
                ns = int(float(ev.get("t", 0.0)) * 1e9)
                w.add_message(
                    channels[kind],
                    log_time=ns,
                    publish_time=ns,
                    data=json.dumps(ev, ensure_ascii=False).encode(),
                )
            w.finish()
        return dst


def read_events(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def summarize_events(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """事件流 → 统计：各技能成功 / 失败次数与失败原因、恢复次数、中断、定位误差（有真值时）。"""
    skills: dict[str, Counter[str]] = {}
    reasons: Counter[str] = Counter()
    recoveries: Counter[str] = Counter()
    loc_err: list[float] = []
    missions = {"total": 0, "succeeded": 0}
    for ev in events:
        k = ev.get("kind")
        if k == "skill" and ev.get("phase") == "end":
            c = skills.setdefault(str(ev.get("name")), Counter())
            c[str(ev.get("status"))] += 1
            if ev.get("status") != "succeeded":
                reasons[f"{ev.get('name')}: {str(ev.get('reason', ''))[:60]}"] += 1
        elif k == "recovery":
            recoveries[str(ev.get("name"))] += 1
        elif k == "pose" and ev.get("true_x") is not None:
            loc_err.append(
                math.hypot(
                    float(ev["x"]) - float(ev["true_x"]), float(ev["y"]) - float(ev["true_y"])
                )
            )
        elif k == "mission" and ev.get("phase") == "end":
            missions["total"] += 1
            missions["succeeded"] += int(bool(ev.get("success")))
    return {
        "missions": missions,
        "skills": {k: dict(v) for k, v in skills.items()},
        "failure_reasons": dict(reasons.most_common()),
        "recoveries": dict(recoveries),
        "localization_error_m": (
            {
                "median": float(np.median(loc_err)),
                "p95": float(np.percentile(loc_err, 95)),
                "max": float(max(loc_err)),
            }
            if loc_err
            else None
        ),
    }
