"""迭代 v36：诊断包带装配清单与指纹 / 漂移 / 监督状态。"""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

M = [{"name": "ssm", "enabled": True, "source": "默认", "detail": ""}]


class DiagAssemblyTest(unittest.TestCase):
    def _export(self, service):  # type: ignore[no-untyped-def]
        from emb_apps.diagnostics import export

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        z = export(service, Path(tmp.name) / "out", Path(tmp.name) / "data", "t")
        with zipfile.ZipFile(z) as f:
            return {Path(n).name: n for n in f.namelist()}, z

    def test_manifest_and_assembly_files(self) -> None:
        status = {
            "assembly_fingerprint": "abc123def456",
            "assembly_drift": {},
            "supervisor": {"mode": "off"},
        }
        svc = SimpleNamespace(status=lambda: status, events=[], assembly_manifest=M)
        names, z = self._export(svc)
        self.assertIn("manifest.json", names)
        self.assertIn("assembly.json", names)
        with zipfile.ZipFile(z) as f:
            self.assertEqual(json.loads(f.read(names["manifest.json"])), M)
            a = json.loads(f.read(names["assembly.json"]))
        self.assertEqual(a["fingerprint"], "abc123def456")
        self.assertEqual(a["supervisor"], {"mode": "off"})

    def test_no_manifest_no_files(self) -> None:
        names, _ = self._export(SimpleNamespace(status=lambda: {}, events=[]))
        self.assertNotIn("manifest.json", names)


if __name__ == "__main__":
    unittest.main()
