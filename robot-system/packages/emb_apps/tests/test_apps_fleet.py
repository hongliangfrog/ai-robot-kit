"""机队侧代理：心跳、诊断包、OTA 清单验签、远程接管（差距 §2 机队与运维）。"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

from emb_apps.fleet import (
    TakeoverSession,
    build_diagnostic_bundle,
    heartbeat,
    sign_manifest,
    verify_manifest,
)

KEY = b"test-key"


class FleetTest(unittest.TestCase):
    def test_heartbeat(self) -> None:
        hb = heartbeat(
            "r1",
            "4.0.0",
            {
                "state": "fault",
                "fault_explanation": {"code": "E-SAF-001"},
                "battery": {"soc": 0.5},
                "queue": [1, 2],
            },
            flight_records=3,
        )
        self.assertEqual(
            (hb["fault_code"], hb["battery_soc"], hb["queue"], hb["flight_records"]),
            ("E-SAF-001", 0.5, 2, 3),
        )

    def test_bundle_excludes_images_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "rec"
            rec.mkdir()
            (rec / "record.json").write_text("{}")
            (rec / "frames.npz").write_bytes(b"x" * 10)
            log = Path(d) / "a.log"
            log.write_text("hello")
            z = build_diagnostic_bundle(
                Path(d) / "out" / "diag.zip", [rec, log], {"version": "4.0.0"}
            )
            names = zipfile.ZipFile(z).namelist()
            self.assertIn("meta.json", names)
            self.assertIn("a.log", names)
            self.assertIn("rec/record.json", names)
            self.assertNotIn("rec/frames.npz", names)
            z2 = build_diagnostic_bundle(Path(d) / "diag2.zip", [rec], {}, include_images=True)
            self.assertIn("rec/frames.npz", zipfile.ZipFile(z2).namelist())
            z3 = build_diagnostic_bundle(Path(d) / "diag3.zip", [log], {}, max_bytes=1)
            self.assertIn("TRUNCATED.txt", zipfile.ZipFile(z3).namelist())

    def test_manifest_verification(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            pkg = Path(d) / "pkg.tar"
            pkg.write_bytes(b"release")
            m = sign_manifest(
                {
                    "version": "4.1.0",
                    "min_version": "4.0.0",
                    "sha256": hashlib.sha256(b"release").hexdigest(),
                },
                KEY,
            )
            self.assertEqual(verify_manifest(m, KEY, pkg, "4.0.2"), (True, ""))
            self.assertFalse(verify_manifest(m, b"other", pkg, "4.0.2")[0])  # 签名错
            tampered = dict(m, version="9.9.9")
            self.assertEqual(verify_manifest(tampered, KEY, pkg, "4.0.2")[1], "签名无效")
            self.assertIn("最低兼容", verify_manifest(m, KEY, pkg, "3.9.0")[1])
            self.assertIn("不是更新", verify_manifest(m, KEY, pkg, "4.1.0")[1])
            pkg.write_bytes(b"evil")
            self.assertIn("哈希", verify_manifest(m, KEY, pkg, "4.0.2")[1])

    def test_takeover_session(self) -> None:
        t = [0.0]
        s = TakeoverSession(ttl_s=10.0, clock=lambda: t[0])
        tok = s.start("alice")
        self.assertTrue(s.check(tok))
        with self.assertRaises(PermissionError):
            s.start("bob")
        self.assertFalse(s.check("guess"))
        t[0] = 8.0
        self.assertTrue(s.extend(tok))
        t[0] = 17.0
        self.assertEqual(s.operator, "alice")
        t[0] = 19.0
        self.assertFalse(s.active)  # 过期
        tok2 = s.start("bob")
        self.assertTrue(s.end(tok2))
        self.assertFalse(s.active)


if __name__ == "__main__":
    unittest.main()
