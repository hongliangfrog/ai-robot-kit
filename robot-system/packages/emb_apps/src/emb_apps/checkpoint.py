"""任务检查点（产品待办 P6）：异常断电 / 进程崩溃后知道"刚才在干什么、手里有没有东西"。

每个任务开始、每个技能边界写一次检查点（原子写，几十字节，频率低）：
`{task_id, instruction, step, skill, holding: {arm: 物体}, pose, t}`；任务正常结束删除。

重启后 `recover()`：
- 没有检查点 → 正常；
- 有检查点 → 返回 `Recovery`：
  - 手里可能有东西（检查点里 holding 非空）→ 建议 `put_down`（在当前位置附近台面放下，或原地张开前先让人确认）；
  - 任务没做完 → **不自动续做**（世界可能已经变了），在控制台显示"上次任务'把杯子放到柜台'中断了，要重做吗？"。
服务启动时读取并生成 `task_interrupted` 事件；操作员确认后清除。
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Recovery:
    task_id: str
    instruction: str
    step: int
    skill: str
    holding: dict[str, str] = field(default_factory=dict)
    age_s: float = 0.0

    @property
    def advice(self) -> str:
        if self.holding:
            things = "、".join(self.holding.values())
            return (
                f"上次任务“{self.instruction}”中断时手里可能拿着 {things}。请确认手臂周围安全后，"
                "点“放下”让机器人把它放到最近的台面上，或者手动取下。"
            )
        return f"上次任务“{self.instruction}”在第 {self.step + 1} 步（{self.skill}）中断了。需要的话点“重做”。"

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "step": self.step,
            "skill": self.skill,
            "holding": self.holding,
            "age_s": round(self.age_s, 1),
            "advice": self.advice,
        }


class Checkpoint:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write(
        self,
        task_id: str,
        instruction: str,
        step: int = -1,
        skill: str = "",
        holding: Mapping[str, str | None] | None = None,
        pose: Any = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        d = {
            "task_id": task_id,
            "instruction": instruction,
            "step": int(step),
            "skill": skill,
            "holding": {k: v for k, v in dict(holding or {}).items() if v},
            "pose": pose,
            "t": round(time.time(), 3),
        }
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

    def recover(self) -> Recovery | None:
        if not self.path.is_file():
            return None
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.clear()
            return None
        return Recovery(
            str(d.get("task_id", "")),
            str(d.get("instruction", "")),
            int(d.get("step", -1)),
            str(d.get("skill", "")),
            dict(d.get("holding") or {}),
            max(0.0, time.time() - float(d.get("t", time.time()))),
        )
