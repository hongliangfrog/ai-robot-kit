"""第三轮 v5：激光静默失效（全 inf）时碰撞监控停车；默认不检查（旧行为不变）。替身导航器，不启动仿真。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from emb_core.types import BaseVelocity, Pose2D


def _agent(ranges: np.ndarray):  # type: ignore[no-untyped-def]
    angles = np.linspace(-np.pi, np.pi, len(ranges), endpoint=False)
    nav = SimpleNamespace(
        scan=lambda: (angles, ranges),
        cmd_filters=[],
        last_speed_reason="",
        base=None,
        planner=None,
        config=SimpleNamespace(robot_radius_m=0.25),
    )
    return SimpleNamespace(navigator=nav)


CM = {"polygons": [{"name": "stop", "action": "stop", "box": [0.0, 0.45, -0.3, 0.3]}]}


class LidarSilentTest(unittest.TestCase):
    def _filter(self, ranges: np.ndarray, **extra):  # type: ignore[no-untyped-def]
        from emb_apps.nav_awareness import attach_control_stack

        a = _agent(ranges)
        attach_control_stack(a, {"collision_monitor": {**CM, **extra}})
        (f,) = a.navigator.cmd_filters
        return a, f(BaseVelocity(0.3, 0.0, 0.0, 0.0), Pose2D(0, 0, 0), 0.0)

    def test_all_inf_stops_when_enabled(self) -> None:
        # min_valid_frames: 1 = v5 的单帧行为（v27 默认 3 帧，由 test_safety_lidar_validity 覆盖）
        a, out = self._filter(np.full(72, np.inf), min_valid_ratio=0.3, min_valid_frames=1)
        self.assertEqual((out.vx_m_s, out.vy_m_s, out.wz_rad_s), (0.0, 0.0, 0.0))
        self.assertEqual(a.navigator.last_speed_reason, "collision_monitor:stale")

    def test_all_inf_passes_by_default(self) -> None:
        """默认 min_valid_ratio = 0：开阔场地扫描多为 inf，不能因此停车（旧行为）。"""
        _, out = self._filter(np.full(72, np.inf))
        self.assertAlmostEqual(out.vx_m_s, 0.3)

    def test_healthy_scan_passes(self) -> None:
        _, out = self._filter(np.full(72, 3.0), min_valid_ratio=0.3)
        self.assertAlmostEqual(out.vx_m_s, 0.3)

    def test_single_bad_frame_does_not_stop_by_default(self) -> None:
        """迭代 v27：默认 3 帧——单帧无效（经过玻璃门）不停车。"""
        _, out = self._filter(np.full(72, np.inf), min_valid_ratio=0.3)
        self.assertAlmostEqual(out.vx_m_s, 0.3)


class SsmSilentTest(unittest.TestCase):
    """迭代 v7：SSM 在激光全 inf 时按最保守倍率；默认不检查。"""

    def _hook(self, ranges: np.ndarray, cfg: dict):  # type: ignore[no-untyped-def,type-arg]
        from emb_apps.nav_awareness import attach_ssm

        a = _agent(ranges)
        a.navigator.speed_hooks = []
        a.navigator.static_distance = None
        a.navigator.follower = SimpleNamespace(config=SimpleNamespace(max_linear_m_s=0.3))
        attach_ssm(a, cfg)
        (h,) = a.navigator.speed_hooks
        return h(Pose2D(0, 0, 0), 0.0)

    def test_inf_scan_conservative_when_enabled(self) -> None:
        k, why = self._hook(np.full(72, np.inf), {"min_valid_ratio": 0.3, "min_valid_frames": 1})
        self.assertLess(k, 0.5)
        self.assertEqual(why, "ssm:no_lidar")

    def test_inf_scan_default_unchanged(self) -> None:
        k, why = self._hook(np.full(72, np.inf), {})
        self.assertEqual((k, why), (1.0, ""))


if __name__ == "__main__":
    unittest.main()
