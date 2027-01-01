"""迭代 v27：激光有效性迟滞判定。"""

from __future__ import annotations

import unittest

import numpy as np

GOOD = np.full(36, 3.0)
BAD = np.full(36, np.inf)


class ValidityLatchTest(unittest.TestCase):
    def test_disabled_never_fails(self) -> None:
        from emb_safety.lidar_validity import ValidityLatch

        v = ValidityLatch(0.0)
        self.assertFalse(any(v.update(BAD) for _ in range(10)))

    def test_needs_consecutive_bad_frames(self) -> None:
        from emb_safety.lidar_validity import ValidityLatch

        v = ValidityLatch(0.3, 3)
        self.assertEqual([v.update(BAD), v.update(BAD), v.update(GOOD), v.update(BAD)], [False] * 4)
        self.assertEqual([v.update(BAD), v.update(BAD)], [False, True])

    def test_recovery_hysteresis(self) -> None:
        from emb_safety.lidar_validity import ValidityLatch

        v = ValidityLatch(0.3, 2)
        v.update(BAD)
        self.assertTrue(v.update(BAD))
        self.assertTrue(v.update(GOOD))  # 一帧好不够
        self.assertTrue(v.update(BAD))  # 中间又坏：好帧计数清零
        self.assertTrue(v.update(GOOD))
        self.assertFalse(v.update(GOOD))  # 连续两帧好：恢复

    def test_ratio(self) -> None:
        from emb_safety.lidar_validity import valid_ratio

        r = np.array([1.0, np.inf, 0.01, 2.0])
        self.assertAlmostEqual(valid_ratio(r), 0.5)
        self.assertEqual(valid_ratio(np.zeros(0)), 0.0)


if __name__ == "__main__":
    unittest.main()
