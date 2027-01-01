"""迭代 v6：FusedLocalizer(output="guarded") 不让被 EKF 拒绝的跳变位姿进入导航；默认 match 行为不变。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from emb_core.types import Pose2D


def _loc(output: str):  # type: ignore[no-untyped-def]
    from emb_mapping.fused_localizer import FusedLocalizer

    st = {"match": Pose2D(0.0, 0.0, 0.0), "odom": Pose2D(0.0, 0.0, 0.0)}
    inner = SimpleNamespace(
        corrections=[], last_score=1.0, pose2d=lambda: st["match"], set_pose=lambda p: None
    )
    f = FusedLocalizer(inner, lambda: st["odom"], output=output)
    f.set_pose(Pose2D(0.0, 0.0, 0.0))
    return f, st, inner


class FusedGuardTest(unittest.TestCase):
    def test_default_match_passes_jump_through(self) -> None:
        f, st, inner = _loc("match")
        st["match"] = Pose2D(1.0, 0.0, 0.5)
        inner.corrections.append(1)
        self.assertAlmostEqual(f.pose2d().x_m, 1.0)

    def test_guarded_rejects_jump_with_new_observation(self) -> None:
        f, st, inner = _loc("guarded")
        st["match"] = Pose2D(1.0, 0.0, 0.5)  # 静止时匹配跳 1 m：远超门限
        inner.corrections.append(1)
        before = f._m_guarded.value()
        p = f.pose2d()
        self.assertLess(abs(p.x_m), 0.05)
        self.assertEqual(f.guarded_count, 1)
        self.assertEqual(f._m_guarded.value(), before + 1)  # 迭代 v28：指标同步计数

    def test_guarded_rejects_jump_between_corrections(self) -> None:
        f, st, _ = _loc("guarded")
        st["match"] = Pose2D(0.8, 0.0, 0.0)  # 没有新观测，但外推结果与 EKF 不一致
        self.assertLess(abs(f.pose2d().x_m), 0.05)

    def test_guarded_accepts_consistent_motion(self) -> None:
        f, st, inner = _loc("guarded")
        for k in range(1, 6):
            st["odom"] = Pose2D(0.1 * k, 0.0, 0.0)
            st["match"] = Pose2D(0.1 * k + 0.005, 0.0, 0.0)
            inner.corrections.append(k)
            p = f.pose2d()
        self.assertAlmostEqual(p.x_m, 0.505, places=3)
        self.assertEqual(f.guarded_count, 0)

    def test_repeated_jumps_become_lost(self) -> None:
        f, st, inner = _loc("guarded")
        st["match"] = Pose2D(1.0, 0.0, 0.5)
        for k in range(f.ekf.config.lost_rejections):
            inner.corrections.append(k)
            f.pose2d()
        self.assertTrue(f.lost)

    def test_invalid_mode(self) -> None:
        from emb_mapping.fused_localizer import FusedLocalizer

        with self.assertRaises(ValueError):
            FusedLocalizer(SimpleNamespace(), lambda: Pose2D(0, 0, 0), output="ekf")


if __name__ == "__main__":
    unittest.main()
