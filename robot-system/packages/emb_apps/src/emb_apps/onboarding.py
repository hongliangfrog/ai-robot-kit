"""开箱向导（能力盘点 §不具备 7：装机要工程师，没有开箱向导、手机建图、拍照教物体）。

把工程师在终端里做的事变成控制台里一步一步的向导，每步有"检查 → 做 → 验证"，能中断、能续做：

| 步骤 | 用户做什么 | 机器人做什么 | 完成条件 |
|---|---|---|---|
| welcome | 设管理员口令 | — | 有 admin 账号 |
| hardware | 按提示检查急停、电源 | 自检（不运动） | 自检通过 |
| calibrate | 按提示把手臂摆到零位 | 读关节、写标定 | 标定文件存在 |
| map | 手机上用摇杆遥控机器人走一圈 | 边走边建图（grid_mapper） | 地图覆盖面积 ≥ 阈值、闭合 |
| places | 开到每个地点点"记下这里" | 记录当前位姿 | 至少有 home、charger |
| surfaces | 到每张桌子前点"看一看"并起名 | 台面自动发现 | 至少 1 张台面 |
| objects | 把物体放桌上、拍几张、输名字 | 物体注册（原型库） | 可选 |
| color | 把标定卡放桌上 | 颜色校正 | 可选 |
| trial | 点"试一下" | 执行一条示例任务 | 成功 |

状态持久化 JSON；每一步的"做"由注入的动作函数完成（服务里接真实功能，测试里用替身）。
`next_step()` 给出下一步和提示文字；`complete(step, data)` 验证后前进。
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STEPS: tuple[tuple[str, str, bool], ...] = (
    ("welcome", "设置管理员账号和口令（至少 8 位）", True),
    ("hardware", "确认急停按钮已旋开、电池已接上，然后点“开始自检”（机器人不会动）", True),
    ("calibrate", "把两只手臂轻轻摆到贴纸标出的零位姿态，然后点“记录”", True),
    ("map", "用手机上的摇杆慢慢把机器人开着走一圈（沿墙、经过每个房间），走完点“完成建图”", True),
    ("places", "把机器人开到充电桩前、平时待命的地方和常用地点，每到一处点“记下这里”并起名", True),
    ("surfaces", "把机器人开到每张桌子 / 柜台前，点“看一看”，确认范围后给它起名字", True),
    (
        "objects",
        "（可选）把常用的物体放在桌上，点“拍照”并输入名字；不做也能按颜色和大小指代",
        False,
    ),
    ("color", "（可选）在常用灯光下把颜色标定卡放桌上，点“标定颜色”", False),
    ("trial", "点“试一下”，机器人会执行一条示例任务", True),
)
_NAMES = [s[0] for s in STEPS]


@dataclass
class StepState:
    done: bool = False
    skipped: bool = False
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    finished_s: float = 0.0


class Onboarding:
    def __init__(
        self,
        path: str | Path | None = None,
        validators: Mapping[str, Callable[[Mapping[str, Any]], tuple[bool, str]]] | None = None,
    ) -> None:
        self.path = Path(path) if path else None
        self.validators = dict(validators or {})
        self.steps: dict[str, StepState] = {n: StepState() for n in _NAMES}
        if self.path is not None and self.path.is_file():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            for n, s in d.get("steps", {}).items():
                if n in self.steps:
                    self.steps[n] = StepState(**s)

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"steps": {n: asdict(s) for n, s in self.steps.items()}},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    @property
    def finished(self) -> bool:
        return all(s.done or s.skipped for s in self.steps.values())

    def next_step(self) -> dict[str, Any] | None:
        for name, hint, required in STEPS:
            s = self.steps[name]
            if not (s.done or s.skipped):
                return {
                    "step": name,
                    "hint": hint,
                    "required": required,
                    "error": s.error,
                    "index": _NAMES.index(name) + 1,
                    "total": len(STEPS),
                }
        return None

    def complete(self, step: str, data: Mapping[str, Any] | None = None) -> tuple[bool, str]:
        if step not in self.steps:
            return False, f"没有步骤 {step}"
        nxt = self.next_step()
        # 必须按顺序（后面的步骤依赖前面的结果：没建图就不能标地点）
        if nxt is not None and _NAMES.index(step) > _NAMES.index(nxt["step"]):
            return False, f"请先完成“{nxt['step']}”"
        v = self.validators.get(step)
        ok, why = v(dict(data or {})) if v is not None else (True, "")
        s = self.steps[step]
        s.data = dict(data or {})
        if not ok:
            s.error = why
            self._save()
            return False, why
        s.done, s.error, s.finished_s = True, "", time.time()
        self._save()
        return True, ""

    def skip(self, step: str) -> tuple[bool, str]:
        req = dict((n, r) for n, _, r in STEPS)
        if req.get(step, True):
            return False, "这一步不能跳过"
        self.steps[step].skipped = True
        self._save()
        return True, ""

    def reset(self, step: str) -> None:
        """重做某一步（及其后的所有步骤）。"""
        for n in _NAMES[_NAMES.index(step) :]:
            self.steps[n] = StepState()
        self._save()

    def to_dict(self) -> dict[str, Any]:
        return {
            "finished": self.finished,
            "next": self.next_step(),
            "steps": [
                {"step": n, "hint": h, "required": r, **asdict(self.steps[n])} for n, h, r in STEPS
            ],
        }


# ---------------------------------------------------------------- 默认验证器（纯数据检查）


def validate_places(data: Mapping[str, Any]) -> tuple[bool, str]:
    places = dict(data.get("places") or {})
    missing = [p for p in ("home", "charger") if p not in places]
    return (not missing, f"还缺地点：{'、'.join(missing)}" if missing else "")


def validate_map(data: Mapping[str, Any], min_area_m2: float = 8.0) -> tuple[bool, str]:
    area = float(data.get("free_area_m2", 0.0))
    if area < min_area_m2:
        return False, f"地图只覆盖了 {area:.1f} m²，请再多走几个地方（至少 {min_area_m2:.0f} m²）"
    return True, ""


def validate_surfaces(data: Mapping[str, Any]) -> tuple[bool, str]:
    s = dict(data.get("surfaces") or {})
    unnamed = [k for k, v in s.items() if not (v or {}).get("names")]
    if not s:
        return False, "至少登记一张桌子或柜台"
    if unnamed:
        return False, f"请给这些台面起名字：{'、'.join(unnamed)}"
    return True, ""


DEFAULT_VALIDATORS = {"places": validate_places, "map": validate_map, "surfaces": validate_surfaces}
