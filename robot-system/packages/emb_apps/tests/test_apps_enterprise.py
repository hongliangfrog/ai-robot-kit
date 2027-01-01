"""企业级（docs/history/enterprise-todo.md）：审计哈希链、限流、SSO（JWT）、SLA 报表、集成签名、机队站点。"""

from __future__ import annotations

import hashlib
import hmac
import json
import tempfile
import unittest
from pathlib import Path


class AuditTest(unittest.TestCase):
    def test_hash_chain_detects_tamper_and_redacts(self) -> None:
        from emb_apps.audit import AuditLog

        with tempfile.TemporaryDirectory() as d:
            al = AuditLog(d)
            al.record(
                "alice", "POST /tasks", "t1", role="user", ip="10.0.0.2", instruction="拿杯子"
            )
            al.record("bob", "POST /users", "carol", role="admin", password="hunter22", token="x")
            self.assertEqual(al.verify(), (True, "2 条记录完整"))
            al2 = AuditLog(d)  # 重启后接着链
            al2.record("alice", "DELETE /tasks/t1")
            self.assertTrue(al2.verify()[0])
            recs = list(al2.records())
            self.assertEqual(recs[1]["detail"]["password"], "***")
            self.assertEqual(recs[1]["detail"]["token"], "***")
            f = sorted(Path(d).glob("audit-*.jsonl"))[0]
            lines = f.read_text().splitlines()
            r = json.loads(lines[0])
            r["actor"] = "mallory"
            lines[0] = json.dumps(r, ensure_ascii=False)
            f.write_text("\n".join(lines) + "\n")
            ok, msg = AuditLog(d).verify()
            self.assertFalse(ok)
            self.assertIn("第 1 条", msg)
            self.assertIn("alice", al2.export_csv(actor="alice"))


class RateLimitTest(unittest.TestCase):
    def test_login_strict_estop_exempt(self) -> None:
        from emb_apps.ratelimit import RateLimiter

        t = [0.0]
        rl = RateLimiter(clock=lambda: t[0])
        res = [rl.check("POST", "/login", "1.2.3.4")[0] for _ in range(7)]
        self.assertEqual(res, [True] * 5 + [False] * 2)
        self.assertTrue(all(rl.check("POST", "/estop", "1.2.3.4")[0] for _ in range(100)))
        t[0] += 5.0
        self.assertTrue(rl.check("POST", "/login", "1.2.3.4")[0])
        self.assertTrue(rl.check("POST", "/login", "5.6.7.8")[0])  # 按 IP 隔离


class SsoTest(unittest.TestCase):
    def _jwt(self, claims: dict, key: bytes) -> str:
        from emb_apps.sso import b64url_encode

        h = b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
        p = b64url_encode(json.dumps(claims).encode())
        s = b64url_encode(hmac.new(key, f"{h}.{p}".encode(), hashlib.sha256).digest())
        return f"{h}.{p}.{s}"

    def test_jwt_checks(self) -> None:
        from emb_apps.sso import JwtError, decode_jwt

        key = b"s" * 32
        base = {
            "iss": "https://sso.x",
            "aud": "robot",
            "exp": 2000,
            "nonce": "n1",
            "groups": ["nurses"],
        }
        c = decode_jwt(
            self._jwt(base, key), {}, "robot", "https://sso.x", "n1", now=1000, hs_secret=key
        )
        self.assertEqual(c["groups"], ["nurses"])
        for bad, why in (
            ({**base, "iss": "https://evil"}, "iss"),
            ({**base, "aud": "other"}, "aud"),
            ({**base, "exp": 100}, "过期"),
            ({**base, "nonce": "n2"}, "nonce"),
        ):
            with self.assertRaises(JwtError, msg=why):
                decode_jwt(
                    self._jwt(bad, key), {}, "robot", "https://sso.x", "n1", now=1000, hs_secret=key
                )
        with self.assertRaises(JwtError):
            decode_jwt(
                self._jwt(base, b"w" * 32),
                {},
                "robot",
                "https://sso.x",
                "n1",
                now=1000,
                hs_secret=key,
            )
        from emb_apps.sso import b64url_encode

        none_tok = ".".join(
            [b64url_encode(b'{"alg":"none"}'), b64url_encode(json.dumps(base).encode()), ""]
        )
        with self.assertRaises(JwtError):
            decode_jwt(none_tok, {}, "robot", "https://sso.x", now=1000, hs_secret=key)

    def test_rs256_verify(self) -> None:
        """e = 1 时 RSA 验证退化为"签名 = 编码消息"，可以在不生成密钥的情况下检查 PKCS#1 v1.5 编码与比较逻辑。"""
        from emb_apps.sso import _SHA256_PREFIX, verify_rs256

        n = (1 << 2047) + 1  # 2048 位模数（数值本身不重要，e = 1）
        k = (n.bit_length() + 7) // 8
        msg = b"hello"
        digest = hashlib.sha256(msg).digest()
        em = (
            b"\x00\x01"
            + b"\xff" * (k - 3 - len(_SHA256_PREFIX) - len(digest))
            + b"\x00"
            + _SHA256_PREFIX
            + digest
        )
        self.assertTrue(verify_rs256(msg, em, n, 1))
        self.assertFalse(verify_rs256(b"hellO", em, n, 1))
        self.assertFalse(verify_rs256(msg, em[1:], n, 1))  # 长度不对

    def test_oidc_state_and_roles(self) -> None:
        from emb_apps.sso import JwtError, OidcClient

        meta = {
            "issuer": "https://sso.x",
            "authorization_endpoint": "https://sso.x/auth",
            "token_endpoint": "https://sso.x/token",
            "jwks_uri": "https://sso.x/jwks",
        }
        client = OidcClient(
            "https://sso.x",
            "robot",
            "https://r/cb",
            role_map={"nurses": "user", "ops": "operator"},
            http=lambda url, body, h: json.dumps(
                meta if "well-known" in url else {"keys": []}
            ).encode(),
        )
        url, state = client.authorize_url()
        self.assertIn("state=" + state, url)
        with self.assertRaises(JwtError):
            client.exchange("code", "forged-state")
        self.assertEqual(client.role_of({"groups": ["nurses", "ops"]}), "operator")
        self.assertIsNone(client.role_of({"groups": ["visitors"]}))
        with self.assertRaises(ValueError):
            OidcClient("http://sso.x", "robot", "https://r/cb")


class ReportsTest(unittest.TestCase):
    def test_sla(self) -> None:
        from emb_apps.reports import compute, csv_rows, markdown

        ev = [
            {
                "kind": "state",
                "old": "idle",
                "new": "fault",
                "t": 100.0,
                "reason": "estop: operator",
            },
            {"kind": "state", "old": "fault", "new": "idle", "t": 400.0},
            {"kind": "task_finished", "status": "succeeded", "t": 500.0},
            {
                "kind": "task_finished",
                "status": "failed",
                "t": 600.0,
                "explanation": {"code": "E-MAN-002"},
            },
            {"kind": "state", "old": "idle", "new": "fault", "t": 5000.0},  # 维护窗口内：不计
        ]
        rep = compute(ev, 0.0, 10000.0, maintenance=[(4900.0, 5500.0)])
        self.assertEqual(rep.faults, 1)
        self.assertAlmostEqual(rep.fault_s, 300.0)
        self.assertAlmostEqual(rep.availability, 1 - 300 / 9400, places=5)
        self.assertEqual(rep.to_dict()["top_codes"], [("E-MAN-002", 1)])
        self.assertEqual(rep.interventions, 1)
        self.assertIn("可用率", markdown(rep, "robot01"))
        self.assertIn("robot01", csv_rows({"robot01": rep}))


class IntegrationsTest(unittest.TestCase):
    def test_signed_delivery_retry_and_dead_letter(self) -> None:
        from emb_apps.integrations import Integrations, verify_inbound

        t = [1000.0]
        got: list[tuple[str, bytes, dict]] = []
        fail = {"n": 2}

        def post(url: str, body: bytes, headers: dict) -> int:
            got.append((url, body, dict(headers)))
            if fail["n"]:
                fail["n"] -= 1
                return 500
            return 200

        ig = Integrations(
            "robot01", post=post, max_attempts=3, base_delay_s=1.0, clock=lambda: t[0]
        )
        s = ig.subscribe("https://hooks.example.com/robot", ["task_finished"], b"k" * 32)
        ig.on_event({"kind": "state", "new": "idle"})  # 没订阅
        ig.on_event({"kind": "task_finished", "status": "succeeded", "t": 999.0})
        ig.pump()
        t[0] += 1.0
        ig.pump()
        t[0] += 2.0
        ig.pump()
        self.assertEqual((len(got), ig.sent), (3, 1))
        _, body, headers = got[-1]
        self.assertTrue(verify_inbound(headers, body, s.secret, now=t[0]))
        self.assertFalse(verify_inbound(headers, body + b"x", s.secret, now=t[0]))
        self.assertFalse(verify_inbound(headers, body, s.secret, now=t[0] + 1000))  # 过期（防重放）
        fail["n"] = 99
        ig.on_event({"kind": "task_finished", "status": "failed"})
        for _ in range(5):
            ig.pump()
            t[0] += 10
        self.assertEqual(len(ig.dead), 1)
        self.assertEqual(ig.redeliver_dead(), 1)
        with self.assertRaises(ValueError):
            ig.subscribe("http://evil.example.com", ["*"], b"k" * 32)


class FleetSitesTest(unittest.TestCase):
    def test_site_scoped_rollout_and_view(self) -> None:
        import os

        from emb_apps.fleet_server import FleetState

        os.environ["EMB_FLEET_SITE_TOKENS"] = "院区A=site-a-token-0123456789"
        try:
            s = FleetState(None, "admin-token-0123456789", "enroll-01")
        finally:
            del os.environ["EMB_FLEET_SITE_TOKENS"]
        ta = s.register("a1", "1.0.0", "enroll-01", site="院区A")
        tb = s.register("b1", "1.0.0", "enroll-01", site="院区B")
        s.create_rollout("1.1.0", "https://ota.example.com/m.json", 100, sites=["院区A"])
        self.assertIsNotNone(s.next_for(ta))
        self.assertIsNone(s.next_for(tb))
        self.assertEqual(
            [r["robot_id"] for r in s.robots_view(s.sites_for("site-a-token-0123456789"))], ["a1"]
        )
        self.assertIsNone(s.sites_for("admin-token-0123456789"))
        self.assertEqual(s.sites_for("nobody"), [])


if __name__ == "__main__":
    unittest.main()
