"""手里还拿着东西、新任务要空手时先放下（J3 20261028：方块没放成，下一句「把杯子放到碗里」直接 planning_failed）。

用真实的技能目录和规则文件（configs/task/humanoid_*.yaml），执行器换成只记录指令的假执行器，不起仿真。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from emb_apps.humanoid import HumanoidAgent
from emb_core.config import load_yaml
from emb_task.catalog import SkillCatalog
from emb_task.executor import TaskResult
from emb_task.rule_planner import RuleBasedPlanner

CFG = Path(__file__).resolve().parents[3] / "configs" / "task"


class _Skill:
    def __init__(self, name: str, owner: _Exec) -> None:
        self.name, self._owner = name, owner

    def execute(self, args):
        from emb_core.interfaces import SkillResult, SkillStatus

        self._owner.ran.append(f"{self.name}({','.join(map(str, args.values()))})")
        return SkillResult(SkillStatus.SUCCEEDED, "ok")


class _Exec:
    def __init__(self) -> None:
        self._catalog = SkillCatalog.load(CFG / "humanoid_skills.yaml")
        rules = load_yaml(CFG / "humanoid_rules.yaml")
        self._planner = RuleBasedPlanner(rules["rules"], rules.get("aliases"), rules.get("derived"))
        self._skills = {n: _Skill(n, self) for n in self._catalog.names}
        self.ran: list[str] = []

    def run(self, instruction, state=None, scene=None):
        self.ran.append(instruction)
        return TaskResult(instruction=instruction, success=True, reason="completed")


def _agent() -> SimpleNamespace:
    return SimpleNamespace(executor=_Exec(), HELD_LABEL=HumanoidAgent.HELD_LABEL)


def test_holding_cube_and_new_pick_puts_it_down_first() -> None:
    a = _agent()
    r = HumanoidAgent._put_down_first(a, "把杯子放到碗里", {"holding": "cube"})
    assert r is not None and r.success, r.reason
    # 不再「抓」：直接去柜台放下
    assert a.executor.ran == ["navigate_to(counter)", "place(counter)"]


def test_empty_hand_or_task_that_uses_the_held_object_does_nothing() -> None:
    a = _agent()
    assert HumanoidAgent._put_down_first(a, "把杯子放到碗里", {"holding": None}) is None
    assert HumanoidAgent._put_down_first(a, "去沙发", {"holding": "cube"}) is None
    assert a.executor.ran == []
