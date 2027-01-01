"""产业级清单 1.7 / 1.8 / 1.9 / 1.10（docs/history/industrial-todo.md）：符号规划、任务分配、数据增强、SSM、停止类别、
预测性维护、故障注入。"""

from __future__ import annotations

import math
import unittest

import numpy as np


class SymbolicAllocationTest(unittest.TestCase):
    def test_household_plan(self) -> None:
        from emb_task.symbolic import household_domain

        dom = household_domain()
        objs = {"place": ["home", "table", "counter"], "obj": ["cup", "bowl"]}
        init = {
            "robot_at home",
            "handempty",
            "on cup table",
            "on bowl counter",
            "clear cup",
            "clear bowl",
            "container bowl",
        }
        plan = dom.plan(init, {"in cup bowl"}, objs)
        self.assertEqual(
            plan,
            [
                ("goto", ("home", "table")),
                ("pick", ("cup", "table")),
                ("goto", ("table", "counter")),
                ("put_in", ("cup", "bowl", "counter")),
            ],
        )
        self.assertEqual(dom.plan(init, {"on cup table"}, objs), [])
        self.assertIsNone(dom.plan(init, {"in bowl cup"}, objs))  # cup 不是容器

    def test_assign_and_auction(self) -> None:
        from emb_task.allocation import RobotInfo, TaskInfo, assign, auction

        robots = [
            RobotInfo("r1", (0, 0)),
            RobotInfo("r2", (10, 0)),
            RobotInfo("r3", (5, 5), soc=0.15),
        ]
        tasks = [
            TaskInfo("t1", (9, 0)),
            TaskInfo("t2", (1, 0)),
            TaskInfo("t3", (5, 4), required=frozenset({"fly"})),
        ]
        a = assign(robots, tasks)
        self.assertEqual(sorted(a.pairs), [("r1", "t2"), ("r2", "t1")])
        self.assertEqual(a.unassigned, ["t3"])  # 没有能力 / 电量不够的不分
        b = auction(robots, tasks[:2])
        self.assertEqual(len(b.pairs), 2)


class AugmentTest(unittest.TestCase):
    def test_augmentations_preserve_shape_and_dtype(self) -> None:
        from emb_policies.augment import (
            DartPerturb,
            color_jitter,
            cutout,
            gaussian_noise,
            random_crop_resize,
            random_shift,
            state_noise,
        )

        rng = np.random.default_rng(0)
        img = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
        for f in (color_jitter, random_shift, random_crop_resize, gaussian_noise, cutout):
            out = f(img, np.random.default_rng(1))
            self.assertEqual((out.shape, out.dtype), (img.shape, np.uint8), f.__name__)
        self.assertTrue(
            np.array_equal(
                color_jitter(img, np.random.default_rng(3)),
                color_jitter(img, np.random.default_rng(3)),
            )
        )
        sh = random_shift(img, np.random.default_rng(2), pad=4)
        self.assertFalse(np.array_equal(sh, img))
        self.assertEqual(state_noise(np.zeros(5), rng, 0.01).shape, (5,))
        d = DartPerturb(0.05, np.random.default_rng(0))
        self.assertFalse(np.allclose(d.execute(np.zeros(3)), 0))
        d.update(0.2)
        self.assertGreater(d.sigma, 0.05)


class SafetyStopTest(unittest.TestCase):
    def test_ssm_values(self) -> None:
        from emb_safety.ssm import SsmParams, allowed_speed, separation, speed_scale

        p = SsmParams()
        self.assertEqual(allowed_speed(0.2, p), 0.0)  # 太近：必须停
        self.assertEqual(allowed_speed(10.0, p), p.v_max)  # 很远：不限速
        v = allowed_speed(0.8, p)
        self.assertGreater(v, 0.0)
        if v < p.v_max:
            self.assertAlmostEqual(separation(v, p), 0.8, delta=1e-6)  # 正好用完分离距离
        self.assertLessEqual(speed_scale(0.5, p), 1.0)

    def test_stop_categories(self) -> None:
        from emb_safety.stop_categories import CAT0, CAT1, CAT2, StopManager

        t = [0.0]
        ev: list[str] = []
        stopped = {"v": False}
        sm = StopManager(
            lambda: stopped["v"],
            lambda: ev.append("hold"),
            lambda: ev.append("off"),
            ss1_timeout_s=1.0,
            clock=lambda: t[0],
        )
        sm.request(CAT2, "有人靠近")
        self.assertEqual(ev, [])  # 还没停下
        stopped["v"] = True
        sm.tick()
        self.assertEqual(ev, ["hold"])
        self.assertTrue(sm.release())  # 类别 2：条件解除即可
        stopped["v"] = False
        sm.request(CAT1, "急停按钮")
        self.assertTrue(sm.powered)
        t[0] = 1.5
        sm.tick()  # 受控停止超时 → 断电
        self.assertFalse(sm.powered)
        self.assertFalse(sm.release())  # 类别 1：需要人工复位
        self.assertTrue(sm.release(manual_reset=True))
        sm.request(CAT2, "x")
        sm.request(CAT0, "监督失联")
        self.assertEqual(sm.active, CAT0)  # 取最严格
        sm.request(CAT2, "y")
        self.assertEqual(sm.active, CAT0)


class PredictiveTest(unittest.TestCase):
    def test_trend_eta_and_cusum(self) -> None:
        from emb_apps.predictive import ComponentHealth, Cusum, Trend

        tr = Trend(half_life_h=1000)
        for h in range(48):
            tr.add(float(h), 40.0 + 0.2 * h)
        self.assertAlmostEqual(tr.slope_per_h(), 0.2, delta=0.01)
        eta = tr.hours_to(65.0, 47.0)
        assert eta is not None
        self.assertAlmostEqual(eta, (65 - 49.4) / 0.2, delta=3)
        # CUSUM 是统计检测：单个随机种子上"不许误报"是脆弱的断言。按 300 个种子检查误报率与检出率
        false_alarms = detected = 0
        for s in range(300):
            rng = np.random.default_rng(s)
            cs = Cusum(warmup=30)
            if any(cs.add(float(1.0 + rng.normal(0, 0.05))) for _ in range(60)):
                false_alarms += 1
                continue
            if any(
                cs.add(float(1.12 + rng.normal(0, 0.05))) == "up" for _ in range(30)
            ):  # 均值升高 12%（约 2.4σ）
                detected += 1
        self.assertLess(false_alarms / 300, 0.06)  # 30 个无变化样本内误报 < 6%
        self.assertGreater(detected / (300 - false_alarms), 0.98)  # 偏移 30 个样本内几乎必检出
        ch = ComponentHealth("左臂 3 号舵机")
        ch.add_metric("温度", 65.0)
        for h in range(48):
            ch.observe("温度", float(h), 40.0 + 0.3 * h)
        rep = ch.report(47.0)
        self.assertLess(float(rep["health"]), 1.0)  # type: ignore[arg-type]
        # 建议文本在单位前有空格（"温度 约 36 小时后"），按分词检查，不依赖紧邻
        advice = " ".join(rep["advice"])  # type: ignore[arg-type]
        self.assertIn("小时后达到上限", advice.replace(" ", ""))


class FaultInjectionTest(unittest.TestCase):
    def test_faults(self) -> None:
        from emb_core.errors import HardwareError
        from emb_eval.fault_injection import Fault, FaultPlan, FaultyDevice

        class Cam:
            name = "head"

            def __init__(self) -> None:
                self.k = 0

            def read(self) -> np.ndarray:
                self.k += 1
                return np.full(3, float(self.k))

        t = [0.0]
        plan = FaultPlan(
            [
                Fault("drop", p=0.5),
                Fault("stuck", after_s=10, duration_s=5),
                Fault("disconnect", after_s=30, duration_s=1),
            ]
        )
        dev = FaultyDevice(
            Cam(), plan, np.random.default_rng(0), clock=lambda: t[0], sleep=lambda s: None
        )
        self.assertEqual(dev.name, "head")  # 非方法属性透传
        drops = 0
        for _ in range(100):
            try:
                dev.read()
            except TimeoutError:
                drops += 1
        self.assertTrue(30 < drops < 70)
        t[0] = 11.0
        vals = []
        for _ in range(20):
            try:
                vals.append(float(dev.read()[0]))
            except TimeoutError:
                pass
        self.assertEqual(len(set(vals)), 1)  # 冻帧
        t[0] = 30.5
        # 断连窗口内每次调用都应抛 HardwareError；丢帧（p = 0.5）先于断连检查时会抛 TimeoutError——两者都是"读失败"，
        # 这里连试 10 次，至少要看到一次 HardwareError（断连被检出），且没有一次读成功
        kinds = []
        for _ in range(10):
            try:
                dev.read()
                kinds.append("ok")
            except HardwareError:
                kinds.append("hw")
            except TimeoutError:
                kinds.append("drop")
        self.assertIn("hw", kinds)
        self.assertNotIn("ok", kinds)
        with self.assertRaises(ValueError):
            FaultPlan([Fault("meteor")])
        noisy = FaultyDevice(
            Cam(), FaultPlan([Fault("noise", value=0.1)]), np.random.default_rng(0)
        )
        self.assertFalse(np.allclose(noisy.read(), 1.0))
        _ = math


if __name__ == "__main__":
    unittest.main()
