"""迭代 v65 ~ v67：能力目录与装配清单。"""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

# 装配清单里可能出现的全部组件名（emb_apps.assembly 中 ManifestEntry 的 name）
KNOWN_COMPONENTS = {
    "hardware",
    "fused_localizer",
    "safety_supervisor",
    "awareness",
    "awareness.people",
    "awareness.terrain",
    "nav_quality",
    "nav_quality.smooth",
    "nav_quality.recovery",
    "nav_quality.localization_guard",
    "local_planner",
    "velocity_smoother",
    "collision_monitor",
    "path_check",
    "global_planner",
    "ssm",
    "docking.v_marker",
    "manipulation.arm_timing",
    "manipulation.trajopt",
    "manipulation.trajectory_tolerance",
    "ft_sensors",
    "imu",
    "generalist",
    "generalist.learning",
    "floors",
    "learned_pick",
    "flight_recorder",
    "telemetry",
    "mission",
    "building_gateway",
    "robot_service",
}


class CapabilitiesTest(unittest.TestCase):
    def test_catalog_valid(self) -> None:
        from emb_apps.capabilities import load_catalog

        cat = load_catalog(ROOT / "configs")
        self.assertGreater(len(cat), 5)
        for c in cat:
            with self.subTest(c["id"]):
                unknown = set(c.get("requires", [])) - KNOWN_COMPONENTS
                self.assertEqual(unknown, set(), f"requires 里有装配清单不存在的组件：{unknown}")
                ev = c.get("evidence")
                if ev:
                    self.assertTrue((ROOT / ev).exists(), f"证据不存在：{ev}")
                self.assertNotEqual(c["status"], "real", "还没有真机验证过的能力，不要标 real")

    def test_known_components_match_assembly_source(self) -> None:
        """KNOWN_COMPONENTS 与 assembly.py 源码里的 ManifestEntry 名字一致（防止两边漂移）。"""
        import re

        src = (ROOT / "packages" / "emb_apps" / "src" / "emb_apps" / "assembly.py").read_text(
            encoding="utf-8"
        )
        names = set(re.findall(r'ManifestEntry\(\s*"([^"]+)"', src))
        names |= {f"awareness.{k}" for k in ("people", "terrain")}
        names |= {f"nav_quality.{k}" for k in ("smooth", "recovery", "localization_guard")}
        names |= {"velocity_smoother", "collision_monitor", "path_check", "global_planner"}
        names.discard("")
        self.assertEqual(names - KNOWN_COMPONENTS, set())

    def test_frozen_modules_marked_in_catalog(self) -> None:
        """docs/product/frozen.md 列出的模块依赖，在能力目录里必须标 frozen: true（工程打磨方案阶段 1）。

        防止"文档说冻结、配置没冻结"再次漂移：之前 find_object / tidy_table / clarify 依赖已冻结的
        通用能力层（generalist），却没有 frozen 标记。
        """
        from emb_apps.capabilities import load_catalog

        frozen_components = {"generalist", "ft_sensors", "building_gateway", "floors"}
        cat = load_catalog(ROOT / "configs")
        for c in cat:
            with self.subTest(c["id"]):
                req = set(c.get("requires", []))
                if req & frozen_components:
                    self.assertTrue(
                        c.get("frozen", False),
                        f"{c['id']} 依赖已冻结组件 {req & frozen_components}，但未标 frozen: true",
                    )

    def test_frozen_configs_are_marked(self) -> None:
        """frozen.md「冻结的配置」表里的每个文件都存在、第一行带【冻结】标记；带标记的文件都在表里。"""
        import re

        doc = (ROOT / "docs" / "product" / "frozen.md").read_text(encoding="utf-8")
        listed = set(re.findall(r"^\| `(configs/[^`]+)` \|", doc, re.M))
        self.assertTrue(listed)
        for f in listed:
            with self.subTest(f):
                self.assertTrue((ROOT / f).read_text(encoding="utf-8").startswith("# 【冻结】"))
        marked = {
            str(p.relative_to(ROOT))
            for p in (ROOT / "configs").rglob("*.yaml")
            if p.read_text(encoding="utf-8").startswith("# 【冻结】")
        }
        self.assertEqual(marked, listed)

    def test_available_reports_frozen_flag(self) -> None:
        from emb_apps.capabilities import available

        cat = [
            {"id": "a", "requires": ["x"], "status": "unit", "frozen": True},
            {"id": "b", "requires": [], "status": "unit"},
        ]
        man = [{"name": "x", "enabled": True}]
        r = {c["id"]: c for c in available(cat, man)}
        self.assertTrue(r["a"]["frozen"])
        self.assertFalse(r["b"]["frozen"])

    def test_available(self) -> None:
        from emb_apps.capabilities import available

        cat = [
            {"id": "a", "requires": ["x", "y"], "status": "unit"},
            {"id": "b", "requires": [], "status": "unit"},
        ]
        man = [{"name": "x", "enabled": True}, {"name": "y", "enabled": False}]
        r = {c["id"]: c for c in available(cat, man)}
        self.assertFalse(r["a"]["available"])
        self.assertEqual(r["a"]["missing"], ["y"])
        self.assertTrue(r["b"]["available"])


if __name__ == "__main__":
    unittest.main()
