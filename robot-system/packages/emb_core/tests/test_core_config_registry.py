from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

from emb_core.clock import RateTimer, SimClock
from emb_core.config import (
    apply_overrides,
    deep_merge,
    get_by_path,
    load_experiment,
    resolve_interpolations,
)
from emb_core.errors import ConfigError, RegistryError
from emb_core.registry import BuildContext, Registry


class TestConfig(unittest.TestCase):
    def test_deep_merge_lists_replaced(self) -> None:
        merged = deep_merge({"a": {"b": 1, "c": [1, 2]}}, {"a": {"c": [3]}, "d": 4})
        self.assertEqual(merged, {"a": {"b": 1, "c": [3]}, "d": 4})

    def test_overrides_yaml_typed(self) -> None:
        cfg = apply_overrides({"a": {"b": 1}}, ["a.b=2.5", "a.c=true", "x.y=[1, 2]"])
        self.assertEqual(cfg, {"a": {"b": 2.5, "c": True}, "x": {"y": [1, 2]}})

    def test_bad_override(self) -> None:
        with self.assertRaises(ConfigError):
            apply_overrides({}, ["novalue"])

    def test_interpolation(self) -> None:
        os.environ["EMB_TEST_VAR"] = "/tmp/x"
        cfg = resolve_interpolations(
            {
                "rate": 30,
                "loop": {"hz": "${rate}", "label": "hz=${rate}"},
                "path": "${env:EMB_TEST_VAR}",
                "fallback": "${env:EMB_TEST_UNSET_VAR,default}",
            }
        )
        self.assertEqual(cfg["loop"]["hz"], 30)
        self.assertEqual(cfg["loop"]["label"], "hz=30")
        self.assertEqual(cfg["path"], "/tmp/x")
        self.assertEqual(cfg["fallback"], "default")

    def test_missing_env_raises(self) -> None:
        os.environ.pop("EMB_TEST_UNSET_VAR", None)
        with self.assertRaises(ConfigError):
            resolve_interpolations({"p": "${env:EMB_TEST_UNSET_VAR}"})

    def test_cycle_detected(self) -> None:
        with self.assertRaises(ConfigError):
            resolve_interpolations({"a": "${b}", "b": "${a}"})

    def test_get_by_path_list_index(self) -> None:
        self.assertEqual(get_by_path({"a": [{"b": 3}]}, "a.0.b"), 3)
        self.assertIsNone(get_by_path({}, "x.y", None))

    def test_load_experiment_with_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "robot").mkdir()
            (root / "experiment").mkdir()
            (root / "robot" / "r1.yaml").write_text("type: sim\njoints: 3\n", encoding="utf-8")
            (root / "experiment" / "e1.yaml").write_text(
                "defaults:\n  - robot: r1\nname: e1\nrobot:\n  joints: 4\n", encoding="utf-8"
            )
            cfg = load_experiment("e1", config_root=root, overrides=["seed=7"])
        self.assertEqual(cfg["robot"], {"type": "sim", "joints": 4})
        self.assertEqual(cfg["seed"], 7)
        self.assertNotIn("defaults", cfg)


class _Thing:
    def __init__(self, value: int = 1) -> None:
        self.value = value


class _Composite:
    def __init__(self, child: Any) -> None:
        self.child = child

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> _Composite:
        return cls(ctx.registry.create("thing", cfg["child"], ctx))


class TestRegistry(unittest.TestCase):
    def test_create_and_from_config(self) -> None:
        reg = Registry()
        reg.add("thing", "t", _Thing)
        reg.add("composite", "c", _Composite)
        obj = reg.create("composite", {"type": "c", "child": {"type": "t", "value": 5}})
        self.assertEqual(obj.child.value, 5)

    def test_duplicate_rejected(self) -> None:
        reg = Registry()
        reg.add("thing", "t", _Thing)
        with self.assertRaises(RegistryError):
            reg.add("thing", "t", _Thing)

    def test_unknown(self) -> None:
        with self.assertRaises(RegistryError):
            Registry().create("thing", {"type": "nope"})

    def test_bad_params_are_config_errors(self) -> None:
        reg = Registry()
        reg.add("thing", "t", _Thing)
        with self.assertRaises(ConfigError):
            reg.create("thing", {"type": "t", "unknown": 1})

    def test_lazy_missing_dependency(self) -> None:
        reg = Registry()
        reg.add_lazy("thing", "x", "emb_nonexistent_module_xyz:Thing")
        self.assertTrue(reg.has("thing", "x"))
        with self.assertRaises(ConfigError):
            reg.get("thing", "x")

    def test_lazy_loads(self) -> None:
        reg = Registry()
        reg.add_lazy("clock", "sim", "emb_core.clock:SimClock")
        self.assertIsInstance(reg.create("clock", {"type": "sim"}), SimClock)


class TestClock(unittest.TestCase):
    def test_sim_clock_sleep_advances(self) -> None:
        clock = SimClock()
        clock.sleep_until_s(1.5)
        self.assertEqual(clock.now_s(), 1.5)
        clock.sleep_until_s(1.0)
        self.assertEqual(clock.now_s(), 1.5)

    def test_rate_timer_steady(self) -> None:
        clock = SimClock()
        timer = RateTimer(clock, 10.0)
        for _ in range(5):
            timer.sleep()
        self.assertAlmostEqual(clock.now_s(), 0.5)
        self.assertEqual(timer.stats.overruns, 0)

    def test_rate_timer_overrun_skips(self) -> None:
        clock = SimClock()
        timer = RateTimer(clock, 10.0)
        clock.advance_s(0.35)  # 一次迭代耗时 0.35 s
        timer.sleep()
        self.assertEqual(timer.stats.overruns, 1)
        self.assertAlmostEqual(clock.now_s(), 0.4)


if __name__ == "__main__":
    unittest.main()
