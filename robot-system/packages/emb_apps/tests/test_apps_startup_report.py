"""迭代 v47：启动报告。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


def _asm():  # type: ignore[no-untyped-def]
    m = [{"name": "ssm", "enabled": True, "source": "默认", "detail": ""}]
    return SimpleNamespace(
        profile="service",
        fingerprint=lambda: "abc123abc123",
        manifest=lambda: m,
        service=SimpleNamespace(fault_reason=""),
    )


class StartupReportTest(unittest.TestCase):
    def test_write_and_latest(self) -> None:
        from emb_apps.startup_report import write_startup_report

        with tempfile.TemporaryDirectory() as tmp:
            p = write_startup_report(Path(tmp), _asm(), True, "humanoid_real_bringup")
            latest = json.loads((Path(tmp) / "startup" / "latest.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), latest)
            self.assertTrue(latest["boot_ok"])
            self.assertEqual(latest["assembly_fingerprint"], "abc123abc123")
            self.assertEqual(latest["experiment"], "humanoid_real_bringup")
            self.assertIn("version", latest["build"])

    def test_keep_limit(self) -> None:
        from emb_apps.startup_report import write_startup_report

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "startup"
            d.mkdir()
            for i in range(5):
                (d / f"2026010{i}_000000.json").write_text("{}", encoding="utf-8")
            write_startup_report(Path(tmp), _asm(), False, keep=3)
            kept = sorted(p.name for p in d.glob("*.json") if p.name != "latest.json")
            self.assertEqual(len(kept), 3)
            self.assertNotIn("20260100_000000.json", kept)


if __name__ == "__main__":
    unittest.main()
