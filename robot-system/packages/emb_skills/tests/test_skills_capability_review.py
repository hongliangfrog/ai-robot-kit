"""能力盘点 2026-09-29：学习型技能（灰度 / 回滚 / 兜底）、安全链运行时降速、双臂接触点、导航钩子。"""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from emb_core.errors import PlanningError
from emb_core.interfaces import SkillResult, SkillStatus
from emb_safety.filters import VelocityLimitFilter
from emb_skills.bimanual import contact_points
from emb_skills.learned import LearnedSkill
from emb_skills.loop import LoopConfig


class Registry:
    def __init__(self, stage: str = "canary") -> None:
        self.v = SimpleNamespace(version="act-v2", stage=stage)
        self.reports: list[bool] = []

    def choose(self, skill: str, key: str) -> object:
        return self.v

    def report(self, skill: str, version: str, ok: bool) -> str:
        self.reports.append(ok)
        return "canary"


class LearnedSkillTest(unittest.TestCase):
    def _skill(
        self, run_ok: bool, fallback_ok: bool = True, factory_raises: bool = False
    ) -> tuple[LearnedSkill, Registry]:
        reg = Registry()

        def factory(v: object) -> object:
            if factory_raises:
                raise FileNotFoundError("model.safetensors")
            return object()

        fb_calls: list[dict] = []

        def fallback(args: dict) -> SkillResult:
            fb_calls.append(dict(args))
            return SkillResult(SkillStatus.SUCCEEDED if fallback_ok else SkillStatus.FAILED, "done")

        sk = LearnedSkill(
            "pick", None, {}, None, LoopConfig(), reg, factory, lambda o: True, fallback
        )
        sk._run_policy = lambda p: SkillResult(  # type: ignore[method-assign]
            SkillStatus.SUCCEEDED if run_ok else SkillStatus.FAILED,
            "policy_success" if run_ok else "timeout",
        )
        sk.fb_calls = fb_calls  # type: ignore[attr-defined]
        return sk, reg

    def test_success_reports_and_no_fallback(self) -> None:
        sk, reg = self._skill(True)
        r = sk.execute({"object": "o1"})
        self.assertTrue(r.ok)
        self.assertEqual(reg.reports, [True])
        self.assertEqual(sk.fb_calls, [])  # type: ignore[attr-defined]
        self.assertEqual(r.info["policy_version"], "act-v2")

    def test_failure_falls_back(self) -> None:
        sk, reg = self._skill(False)
        r = sk.execute({"object": "o1"})
        self.assertTrue(r.ok)
        self.assertEqual(reg.reports, [False])
        self.assertEqual(r.info["fallback"], "timeout")

    def test_load_failure_not_reported(self) -> None:
        sk, reg = self._skill(True, factory_raises=True)
        r = sk.execute({"object": "o1"})
        self.assertTrue(r.ok)
        self.assertEqual(reg.reports, [])
        self.assertIn("load_failed", r.info["fallback"])


class RuntimeScaleTest(unittest.TestCase):
    def test_only_tightens(self) -> None:
        f = VelocityLimitFilter([1.0, 1.0], 0.1)
        f.set_runtime_scale(0.5)
        self.assertEqual(f.runtime_scale, 0.5)
        f.set_runtime_scale(5.0)
        self.assertEqual(f.runtime_scale, 1.0)  # 不能放宽到配置上限以上
        from emb_core.types import JointCommand, JointState

        f.set_runtime_scale(0.5)
        st = JointState(("a", "b"), np.zeros(2))
        d = f.filter(
            JointCommand(np.array([1.0, -1.0])), st
        )  # JointCommand 只有位置（名字在状态里）
        np.testing.assert_allclose(d.command.position_rad, [0.05, -0.05])


class BimanualGeometryTest(unittest.TestCase):
    def test_contact_points_symmetric(self) -> None:
        a, b, u = contact_points([1.0, 2.0, 0.8], [0.0, 2.0], 0.3, 0.1)
        np.testing.assert_allclose(u, [0, 1, 0])
        np.testing.assert_allclose(a, [1.0, 2.15, 0.8])
        np.testing.assert_allclose(b, [1.0, 1.85, 0.8])
        with self.assertRaises(PlanningError):
            contact_points([0, 0, 0], [0, 0], 0.3, 0.1)


class NavHookTest(unittest.TestCase):
    def test_hook_scale_takes_minimum_and_fails_safe(self) -> None:
        from emb_skills.navigation import Navigator

        nav = Navigator.__new__(Navigator)
        nav.speed_hooks = [lambda p, t: (0.6, "a"), lambda p, t: (0.3, "crowded")]
        self.assertAlmostEqual(nav._hook_scale(None, 0.0), 0.3)  # type: ignore[arg-type]
        self.assertEqual(nav.last_speed_reason, "crowded")

        def boom(p: object, t: float) -> tuple[float, str]:
            raise RuntimeError("x")

        nav.speed_hooks = [boom]
        self.assertEqual(nav._hook_scale(None, 0.0), 0.0)  # type: ignore[arg-type]
        self.assertTrue(math.isfinite(nav._hook_scale(None, 0.0)))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
