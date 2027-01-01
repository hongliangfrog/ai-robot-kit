from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from emb_core.errors import ConfigError, SafetyViolation
from emb_core.interfaces import SafetyFilter, SafetyLevel
from emb_core.kinematics import KinematicChain
from emb_core.testing.contracts import SafetyFilterContract
from emb_core.types import JointCommand, JointState
from emb_safety import (
    EffortGuard,
    JointLimitFilter,
    SafetyChain,
    VelocityLimitFilter,
    WorkspaceFilter,
    build_chain,
    load_chain,
    resolve_config,
)

CHAIN = {
    "name": "planar2",
    "joints": [
        {"name": "j1", "xyz_m": [0, 0, 0], "axis": [0, 0, 1]},
        {"name": "j2", "xyz_m": [0.5, 0, 0], "axis": [0, 0, 1]},
    ],
    "tool": {"xyz_m": [0.3, 0, 0]},
}


def state(q: list[float], effort: list[float] | None = None) -> JointState:
    return JointState(names=tuple(f"j{i}" for i in range(len(q))), position_rad=q, effort_nm=effort)


def cmd(q: list[float], hold: bool = False) -> JointCommand:
    return JointCommand(position_rad=q, hold=hold)


class TestJointLimitContract(SafetyFilterContract, unittest.TestCase):
    def make_filter(self) -> SafetyFilter:
        return JointLimitFilter([-1.0, -1.0], [1.0, 1.0], 0.1)

    def make_state(self) -> JointState:
        return state([0.0, 0.0])

    def make_safe_command(self) -> JointCommand:
        return cmd([0.5, -0.5])


class TestWorkspaceContract(SafetyFilterContract, unittest.TestCase):
    def make_filter(self) -> SafetyFilter:
        return WorkspaceFilter(KinematicChain.from_dict(CHAIN), [-1, -1, -0.1], [1, 1, 0.1])

    def make_state(self) -> JointState:
        return state([0.0, 0.0])

    def make_safe_command(self) -> JointCommand:
        return cmd([0.1, 0.1])


class TestFilters(unittest.TestCase):
    def test_joint_limit_clamps_with_margin(self) -> None:
        d = JointLimitFilter([-1.0, -1.0], [1.0, 1.0], 0.1).filter(cmd([2.0, 0.0]), state([0, 0]))
        self.assertEqual(d.level, SafetyLevel.CLAMPED)
        np.testing.assert_allclose(d.command.position_rad, [0.9, 0.0])
        self.assertEqual(d.reasons, ("joint_limit:0",))

    def test_joint_limit_bad_margin(self) -> None:
        with self.assertRaises(ValueError):
            JointLimitFilter([0.0], [0.1], 0.1)

    def test_velocity_limit(self) -> None:
        f = VelocityLimitFilter([1.0, 1.0], period_s=0.1)
        d = f.filter(cmd([0.5, 0.05]), state([0.0, 0.0]))
        self.assertEqual(d.level, SafetyLevel.CLAMPED)
        np.testing.assert_allclose(d.command.position_rad, [0.1, 0.05])
        self.assertEqual(d.reasons, ("velocity_limit:0",))

    def test_workspace_estop(self) -> None:
        f = WorkspaceFilter(KinematicChain.from_dict(CHAIN), [0.5, -1, -0.1], [1, 1, 0.1])
        d = f.filter(cmd([3.0, 0.0]), state([0.1, 0.2]))
        self.assertEqual(d.level, SafetyLevel.ESTOP)
        self.assertTrue(d.command.hold)
        np.testing.assert_allclose(d.command.position_rad, [0.1, 0.2])

    def test_effort_guard(self) -> None:
        f = EffortGuard([1.0, 1.0])
        self.assertEqual(f.filter(cmd([0, 0]), state([0, 0])).level, SafetyLevel.OK)
        d = f.filter(cmd([0, 0]), state([0, 0], effort=[0.5, -1.5]))
        self.assertEqual(d.level, SafetyLevel.ESTOP)
        self.assertEqual(d.reasons, ("effort:1",))

    def test_hold_passes_through(self) -> None:
        d = JointLimitFilter([-1.0], [1.0]).filter(cmd([5.0], hold=True), state([0.0]))
        self.assertEqual(d.level, SafetyLevel.OK)


class TestChain(unittest.TestCase):
    def chain(self) -> SafetyChain:
        return SafetyChain(
            [
                JointLimitFilter([-1.0, -1.0], [1.0, 1.0]),
                VelocityLimitFilter([10.0, 10.0], 0.1),
                EffortGuard([1.0, 1.0]),
            ]
        )

    def test_accumulates_and_latches(self) -> None:
        c = self.chain()
        d = c.filter(cmd([2.0, 0.0]), state([0.0, 0.0]))
        self.assertEqual(d.level, SafetyLevel.CLAMPED)
        self.assertEqual(d.reasons, ("joint_limit:0",))
        d = c.filter(cmd([0.1, 0.0]), state([0.0, 0.0], effort=[2.0, 0.0]))
        self.assertEqual(d.level, SafetyLevel.ESTOP)
        self.assertTrue(c.latched)
        d = c.filter(cmd([0.1, 0.0]), state([0.0, 0.0]))
        self.assertEqual(d.reasons, ("latched",))
        self.assertTrue(d.command.hold)
        c.reset()
        self.assertEqual(c.filter(cmd([0.1, 0.0]), state([0.0, 0.0])).level, SafetyLevel.OK)
        self.assertEqual(c.stats.estops, 2)
        self.assertEqual(c.stats.reasons["joint_limit"], 1)

    def test_strict(self) -> None:
        with self.assertRaises(SafetyViolation):
            self.chain().filter_strict(cmd([2.0, 0.0]), state([0.0, 0.0]))


class TestConfig(unittest.TestCase):
    def cfg(self) -> dict:
        return {
            "schema_version": 1,
            "joint_limits": {"lower_rad": [-1, -1], "upper_rad": [1, 1], "margin_rad": 0.05},
            "velocity_limits": {"max_rad_s": [2, 2]},
            "workspace": {"chain": CHAIN, "min_xyz_m": [-1, -1, -0.1], "max_xyz_m": [1, 1, 0.1]},
            "effort_limits": {"max_abs_nm": [1, 1]},
        }

    def test_build_order(self) -> None:
        c = build_chain(self.cfg(), control_period_s=0.1)
        self.assertEqual(
            [f.name for f in c.filters], ["joint_limit", "velocity_limit", "workspace", "effort"]
        )

    def test_null_rejected(self) -> None:
        cfg = self.cfg()
        cfg["joint_limits"]["lower_rad"] = [None, -1]
        with self.assertRaises(ConfigError):
            build_chain(cfg, 0.1)

    def test_version_and_unknown_fields(self) -> None:
        cfg = self.cfg()
        cfg["schema_version"] = 2
        with self.assertRaises(ConfigError):
            build_chain(cfg, 0.1)
        cfg = self.cfg()
        cfg["typo_section"] = {}
        with self.assertRaises(ConfigError):
            build_chain(cfg, 0.1)

    def test_named_chain_and_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "robot" / "chains").mkdir(parents=True)
            (root / "safety").mkdir()
            (root / "robot" / "chains" / "planar2.yaml").write_text(
                json.dumps(CHAIN), encoding="utf-8"
            )
            cfg = self.cfg()
            cfg["workspace"]["chain"] = "planar2"
            path = root / "safety" / "s.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            chain = load_chain(path, 0.1)
            self.assertEqual(len(chain.filters), 4)
            resolved = resolve_config(cfg, root)
            self.assertEqual(resolved["workspace"]["chain"]["name"], "planar2")


if __name__ == "__main__":
    unittest.main()
