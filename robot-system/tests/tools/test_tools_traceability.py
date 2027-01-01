"""迭代 v73 ~ v74：需求追溯表与风险登记表的完整性（引用的实现 / 证据必须存在，风险必须有对应需求）。"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> dict:  # type: ignore[type-arg]
    return yaml.safe_load((ROOT / "docs" / "quality" / name).read_text(encoding="utf-8"))


class TraceabilityTest(unittest.TestCase):
    def test_requirements_reference_existing_files(self) -> None:
        reqs = _load("requirements.yaml")["requirements"]
        ids = [r["id"] for r in reqs]
        self.assertEqual(len(ids), len(set(ids)))
        for r in reqs:
            with self.subTest(r["id"]):
                self.assertRegex(r["id"], r"^[A-Z]+-\d{3}$")
                self.assertIn(r["level"], ("unit", "sim", "hil"))
                for p in [*r["impl"], *r["verify"]]:
                    self.assertTrue((ROOT / p).exists(), f"{r['id']} 引用的 {p} 不存在")

    def test_risks_mitigated_by_requirements(self) -> None:
        reqs = {r["id"] for r in _load("requirements.yaml")["requirements"]}
        risks = _load("risks.yaml")["risks"]
        for k in risks:
            with self.subTest(k["id"]):
                self.assertIn(k["severity"], (1, 2, 3, 4, 5))
                self.assertIn(k["likelihood"], (1, 2, 3, 4, 5))
                for m in k["mitigations"]:
                    self.assertIn(m, reqs, f"{k['id']} 的缓解措施 {m} 不在需求表里")
                if k["severity"] * k["likelihood"] >= 12:
                    self.assertTrue(k.get("residual"), f"{k['id']} 风险等级高，必须写残余风险")

    def test_every_safety_requirement_has_risk(self) -> None:
        reqs = [
            r["id"]
            for r in _load("requirements.yaml")["requirements"]
            if r["id"].startswith("SAF-")
        ]
        covered = {m for k in _load("risks.yaml")["risks"] for m in k["mitigations"]}
        self.assertEqual([r for r in reqs if r not in covered], [])

    def test_matrix_in_sync(self) -> None:
        """docs/quality/traceability.md 由 tools/quality_report.py 生成：每条需求都出现。"""
        md = (ROOT / "docs" / "quality" / "traceability.md").read_text(encoding="utf-8")
        for r in _load("requirements.yaml")["requirements"]:
            self.assertTrue(
                re.search(rf"\| {r['id']} \|", md),
                f"traceability.md 缺 {r['id']}（运行 tools/quality_report.py）",
            )


if __name__ == "__main__":
    unittest.main()
