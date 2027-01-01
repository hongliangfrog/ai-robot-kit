"""平台缺口 G5 / G6：全身协调、力控技能（接触检测、守护移动、恒力擦拭、搜孔插入）。"""

from __future__ import annotations

import math
import unittest

import numpy as np


class _Chain:
    """2 连杆平面臂（基座系 x/y 平面，高度 0）。"""

    num_joints = 2

    def tcp_position_m(self, q):  # type: ignore[no-untyped-def]
        return np.array(
            [
                0.3 * math.cos(q[0]) + 0.25 * math.cos(q[0] + q[1]),
                0.3 * math.sin(q[0]) + 0.25 * math.sin(q[0] + q[1]),
                0.0,
            ]
        )


class WholeBodyTest(unittest.TestCase):
    def _wb(self, **kw):  # type: ignore[no-untyped-def]
        from emb_skills.whole_body import WholeBody, WholeBodyConfig

        return WholeBody(
            _Chain(), np.eye(4), np.array([-2.5, -2.5]), np.array([2.5, 2.5]), WholeBodyConfig(**kw)
        )

    def test_reaches_far_target_using_base(self) -> None:
        wb = self._wb()
        base, q = np.array([0.0, 0.0, 0.0]), np.array([0.3, 0.6])
        target = np.array([1.5, 0.4, 0.0])  # 超出手臂工作空间
        dt = 0.05
        for _ in range(600):
            (vx, vy, wz), dq, err = wb.step(base, q, target, dt)
            c, s = math.cos(base[2]), math.sin(base[2])
            base = base + np.array([c * vx - s * vy, s * vx + c * vy, wz]) * dt
            q = q + dq
            if err < 0.01:
                break
        self.assertLess(err, 0.01)
        self.assertGreater(base[0], 0.5)  # 底盘动了

    def test_near_target_prefers_arm(self) -> None:
        wb = self._wb(base_weight=50.0, base_yaw_weight=50.0)
        base, q = np.array([0.0, 0.0, 0.0]), np.array([0.3, 0.6])
        p0 = wb.tcp_world(base, q)
        (vx, vy, wz), dq, _ = wb.step(base, q, p0 + np.array([0.02, 0.0, 0.0]), 0.05)
        self.assertLess(math.hypot(vx, vy), float(np.max(np.abs(dq))) / 0.05)

    def test_diff_drive_no_lateral(self) -> None:
        wb = self._wb(holonomic=False)
        (vx, vy, wz), _, _ = wb.step(
            np.zeros(3), np.array([0.3, 0.6]), np.array([0.0, 1.5, 0.0]), 0.05
        )
        self.assertEqual(vy, 0.0)


class _Wall:
    """z = 0 处的弹性表面（刚度 k N/m）+ (0.01, 0.01) 处半径 2 mm 的孔。"""

    def __init__(self, k: float = 2000.0) -> None:
        self.k = k
        self.p = np.array([0.0, 0.0, 0.05])

    def move(self, p):  # type: ignore[no-untyped-def]
        self.p = np.asarray(p, float).copy()
        return True

    def force(self):  # type: ignore[no-untyped-def]
        in_hole = math.hypot(self.p[0] - 0.01, self.p[1] - 0.01) < 0.002
        pen = -self.p[2] if not in_hole else 0.0
        return np.array([0.0, 0.0, self.k * max(0.0, pen)])


class ForceSkillsTest(unittest.TestCase):
    def test_contact_detector_ignores_single_spike(self) -> None:
        from emb_skills.force_skills import ContactDetector

        d = ContactDetector(threshold_n=3.0, hold_frames=3)
        seq = [0.1, 0.2, 10.0, 0.1, 0.2, 5.0, 6.0, 7.0]
        hits = [d.update([0, 0, f]) for f in seq]
        self.assertEqual(hits.index(True), 7)

    def test_guarded_move_stops_at_surface(self) -> None:
        from emb_skills.force_skills import guarded_move

        w = _Wall()
        ok, info = guarded_move(
            w.move, w.force, (0.05, 0.05, 0.02), (0, 0, -1), max_dist=0.05, f_stop=4.0
        )
        self.assertTrue(ok)
        self.assertLess(float(np.asarray(info["position"])[2]), 0.0)
        self.assertGreater(float(np.asarray(info["position"])[2]), -0.01)  # 刚过表面就停
        ok, info = guarded_move(w.move, w.force, (0.05, 0.05, 0.2), (0, 0, -1), max_dist=0.05)
        self.assertFalse(ok)
        self.assertEqual(info["reason"], "no_contact")

    def test_wipe_tracks_force(self) -> None:
        from emb_skills.force_skills import wipe

        w = _Wall(k=1000.0)
        path = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.2)]
        ok, info = wipe(w.move, w.force, path, z0=0.0, f_target=8.0)
        self.assertTrue(ok)
        self.assertLess(abs(float(w.force()[2]) - 8.0), 1.0)  # 末端压力收敛到目标附近

    def test_peg_in_hole_spiral(self) -> None:
        from emb_skills.force_skills import peg_in_hole

        w = _Wall()
        # 孔的估计位置偏 4.5 mm（大于孔半径 2 mm：下压时落在表面上，必须螺旋搜索才能找到）
        ok, info = peg_in_hole(
            w.move, w.force, (0.013, 0.0133), z_top=0.02, depth=0.01, max_radius=0.006
        )
        self.assertTrue(ok, info)
        self.assertGreater(info["steps"], 5)  # 确实经过了螺旋搜索
        self.assertEqual(info["reason"], "inserted")
        w2 = _Wall()
        ok, info = peg_in_hole(w2.move, w2.force, (0.05, 0.05), z_top=0.02, max_radius=0.004)
        self.assertFalse(ok)
        self.assertEqual(info["reason"], "hole_not_found")
        w3 = _Wall()
        ok, info = peg_in_hole(
            w3.move, w3.force, (0.0105, 0.0095), z_top=0.02, depth=0.01
        )  # 孔位准确
        self.assertTrue(ok, info)
        self.assertEqual(info["reason"], "inserted_direct")
        self.assertLessEqual(float(w3.p[2]), -0.0099)  # 插到深度


if __name__ == "__main__":
    unittest.main()
