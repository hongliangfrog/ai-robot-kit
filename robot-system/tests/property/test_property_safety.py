"""基于性质的安全测试（产业级清单 1.11）：随机生成大量输入，检查安全链的不变量永远成立。

不依赖 hypothesis（标准库 + numpy 随机），固定种子可复现；失败时打印最小化前的反例。

不变量：
1. 输出永远在关节限位内（留余量）；
2. 单周期位移永远不超过速度上限 × 周期 × 当前降速倍率；
3. 锁存（ESTOP）之后，直到 reset，输出永远是"保持当前位置"；
4. 降速倍率只能收紧：多个来源设置后，生效值 = 最小值，且 ≤ 1；
5. SSM：允许速度随分离距离单调不减，且在该速度下所需分离距离 ≤ 实际距离。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))

from emb_core.interfaces import SafetyLevel
from emb_core.types import JointCommand, JointState

N_CASES = 400


def _chain(period: float = 0.02):  # type: ignore[no-untyped-def]
    from emb_safety.config import build_chain

    return build_chain(
        {
            "schema_version": 1,
            "joint_limits": {
                "lower_rad": [-1.5, -1.0, -2.0],
                "upper_rad": [1.5, 1.0, 2.0],
                "margin_rad": 0.05,
            },
            "velocity_limits": {"max_rad_s": [2.0, 1.5, 3.0]},
        },
        period,
    )


class SafetyProperties(unittest.TestCase):
    def test_limits_and_velocity_always_hold(self) -> None:
        rng = np.random.default_rng(1234)
        lo, hi, vmax, dt = (
            np.array([-1.5, -1.0, -2.0]),
            np.array([1.5, 1.0, 2.0]),
            np.array([2.0, 1.5, 3.0]),
            0.02,
        )
        for case in range(N_CASES):
            ch = _chain(dt)
            scale = float(rng.uniform(0.05, 1.0))
            ch.set_speed_scale(scale, source="test")
            q = rng.uniform(lo, hi)
            for _ in range(10):
                cmd = JointCommand(rng.uniform(-5, 5, 3))  # 离谱的指令也要被兜住
                d = ch.filter(cmd, JointState(("a", "b", "c"), q))
                out = np.asarray(d.command.position_rad)
                if d.level is SafetyLevel.ESTOP:
                    break
                # 限位不变量：输出在 [lo+margin, hi−margin] 内；起点本来就在余量带里时（上电位置 / 被外力推入），
                # 限速优先——允许以限速向安全区回移，但绝不比当前更靠外（不能为了"进区"而产生超速跳变）
                in_lo = np.minimum(lo + 0.05, q)
                in_hi = np.maximum(hi - 0.05, q)
                self.assertTrue(
                    np.all(out >= in_lo - 1e-9) and np.all(out <= in_hi + 1e-9),
                    f"case {case}: 越限 {out}（起点 {q}）",
                )
                self.assertTrue(
                    np.all(np.abs(out - q) <= vmax * dt * scale + 1e-9),
                    f"case {case}: 超速 {out - q}，倍率 {scale}",
                )
                q = out

    def test_latch_holds_until_reset(self) -> None:
        rng = np.random.default_rng(99)
        for _ in range(N_CASES // 4):
            ch = _chain()
            ch.trigger_estop("test")
            q = rng.uniform(-1, 1, 3)
            for _ in range(5):
                d = ch.filter(JointCommand(rng.uniform(-1, 1, 3)), JointState(("a", "b", "c"), q))
                self.assertIs(d.level, SafetyLevel.ESTOP)
                self.assertTrue(d.command.hold)
            ch.reset()
            d = ch.filter(JointCommand(q + 0.001), JointState(("a", "b", "c"), q))
            self.assertIsNot(d.level, SafetyLevel.ESTOP)

    def test_speed_scale_sources_min_and_bounded(self) -> None:
        rng = np.random.default_rng(7)
        for _ in range(N_CASES):
            ch = _chain()
            vals = {}
            for _ in range(int(rng.integers(1, 6))):
                src = str(rng.choice(["canary", "arm_zone", "ssm", "operator"]))
                v = float(rng.uniform(-0.5, 2.0))
                ch.set_speed_scale(v, source=src)
                vals[src] = min(1.0, max(1e-3, v))
            self.assertAlmostEqual(ch.speed_scale, min(vals.values()))
            self.assertLessEqual(ch.speed_scale, 1.0)

    def test_ssm_monotone_and_consistent(self) -> None:
        from emb_safety.ssm import SsmParams, allowed_speed, separation

        rng = np.random.default_rng(5)
        for _ in range(N_CASES):
            p = SsmParams(
                v_human=float(rng.uniform(0.5, 2.0)),
                t_react=float(rng.uniform(0.02, 0.3)),
                a_stop=float(rng.uniform(0.3, 3.0)),
                v_max=float(rng.uniform(0.1, 1.0)),
            )
            ds = np.sort(rng.uniform(0, 5, 20))
            vs = [allowed_speed(float(d), p) for d in ds]
            self.assertTrue(all(b >= a - 1e-12 for a, b in zip(vs, vs[1:])))
            for d, v in zip(ds, vs):
                if v > 0:
                    self.assertLessEqual(separation(v, p), float(d) + 1e-9)


if __name__ == "__main__":
    unittest.main()
