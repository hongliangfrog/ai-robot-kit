"""能力盘点 2026-09-29：例行任务、账号权限、远程接管、错误码（纯逻辑，不依赖仿真）。"""

from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from emb_apps.accounts import Accounts, AuthError, Forbidden, required_role
from emb_apps.explain import explain
from emb_apps.scheduler import Scheduler


class Clock:
    def __init__(self, t: dt.datetime) -> None:
        self.t = t

    def __call__(self) -> dt.datetime:
        return self.t


class SchedulerTest(unittest.TestCase):
    def test_daily_fires_once_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            c = Clock(dt.datetime(2026, 9, 29, 17, 0))  # 周二
            s = Scheduler(Path(d) / "r.json", clock=c)
            r = s.add({"instruction": "收拾一下餐桌", "at": "18:00", "days": "daily"})
            self.assertEqual(s.due(), [])
            c.t = dt.datetime(2026, 9, 29, 18, 0, 30)
            self.assertEqual([x.id for x in s.due()], [r.id])
            self.assertEqual(s.due(), [])  # 同一时间槽不重复
            s2 = Scheduler.load(Path(d) / "r.json", clock=c)  # 重启后也不重复
            self.assertEqual(s2.due(), [])

    def test_missed_too_long_is_skipped(self) -> None:
        c = Clock(dt.datetime(2026, 9, 29, 12, 0))
        s = Scheduler(None, clock=c, catch_up_min=30)
        s.add({"instruction": "收拾一下餐桌", "at": "18:00"})
        c.t = dt.datetime(2026, 9, 29, 19, 30)  # 错过 90 分钟
        self.assertEqual(s.due(), [])
        self.assertEqual(len(s.skipped), 1)

    def test_weekdays_and_quiet_hours(self) -> None:
        c = Clock(dt.datetime(2026, 10, 3, 9, 0))  # 周六
        s = Scheduler(None, clock=c)
        s.add({"instruction": "回家", "at": "09:00", "days": "weekdays"})
        c.t = dt.datetime(2026, 10, 3, 9, 1)
        self.assertEqual(s.due(), [])
        s.quiet_hours = ("22:30", "07:00")
        s.add({"instruction": "巡视", "every_min": 60})
        c.t = dt.datetime(2026, 10, 3, 23, 5)
        self.assertEqual(s.due(), [])  # 静默时段

    def test_validation(self) -> None:
        s = Scheduler(None)
        with self.assertRaises(ValueError):
            s.add({"instruction": "x", "at": "18:00", "every_min": 30})
        with self.assertRaises(ValueError):
            s.add({"instruction": "", "at": "18:00"})


class AccountsTest(unittest.TestCase):
    def test_login_roles_and_lockout(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            t = [1000.0]
            a = Accounts(Path(d) / "u.json", clock=lambda: t[0])
            a.add_user("admin", "correct-horse", "admin")
            a.add_user("kid", "12345678", "viewer")
            s = a.login("admin", "correct-horse")
            self.assertEqual(a.authenticate(s.token).role, "admin")
            v = a.authenticate(a.login("kid", "12345678").token)
            with self.assertRaises(Forbidden):
                a.require(v, "user")
            for _ in range(5):
                with self.assertRaises(AuthError):
                    a.login("kid", "wrong-pass")
            with self.assertRaises(AuthError):
                a.login("kid", "12345678")  # 锁定中
            t[0] += 400
            a.login("kid", "12345678")
            self.assertEqual((Path(d) / "u.json").stat().st_mode & 0o777, 0o600)
            b = Accounts(Path(d) / "u.json")
            self.assertEqual(set(b.users), {"admin", "kid"})
            self.assertNotIn("correct-horse", (Path(d) / "u.json").read_text())

    def test_session_expiry_and_last_admin(self) -> None:
        t = [0.0]
        a = Accounts(None, session_ttl_s=10, clock=lambda: t[0])
        a.add_user("root", "password1", "admin")
        tok = a.login("root", "password1").token
        t[0] = 11
        with self.assertRaises(AuthError):
            a.authenticate(tok)
        with self.assertRaises(ValueError):
            a.remove_user("root", by="x")

    def test_legacy_token_is_admin(self) -> None:
        a = Accounts(None, legacy_token="s3cret")
        self.assertEqual(a.authenticate("s3cret").role, "admin")
        with self.assertRaises(AuthError):
            a.authenticate("nope")

    def test_route_permissions(self) -> None:
        self.assertEqual(required_role("POST", "/estop"), "viewer")  # 急停任何人都能按
        self.assertEqual(required_role("POST", "/tasks/abc/retry"), "user")
        self.assertEqual(required_role("DELETE", "/tasks/abc"), "user")
        self.assertEqual(required_role("POST", "/takeover/cmd"), "operator")
        self.assertEqual(required_role("POST", "/routines/x1/enable"), "operator")
        self.assertEqual(required_role("POST", "/ota/apply"), "admin")
        self.assertEqual(required_role("GET", "/unknown/thing"), "admin")


class FakeService:
    def __init__(self) -> None:
        self.paused = False
        self._paused = False
        self.current = SimpleNamespace(id="t1")
        self.cancelled: list[str] = []
        sent: list = []
        base = SimpleNamespace(send_velocity=sent.append, stop=lambda: sent.append("stop"))
        clock = SimpleNamespace(now_s=lambda: 0.0)
        self.sent = sent
        self.agent = SimpleNamespace(
            session=SimpleNamespace(robot=SimpleNamespace(base=base), clock=clock),
            emit=lambda *a, **k: None,
            say=lambda *a: None,
            manip=SimpleNamespace(stow=lambda: SimpleNamespace(reason="stowed")),
        )

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def cancel(self, tid: str) -> bool:
        self.cancelled.append(tid)
        return True


class TakeoverTest(unittest.TestCase):
    def test_lifecycle_clamps_and_single_operator(self) -> None:
        from emb_apps.takeover import MAX_V, TakeoverController

        svc = FakeService()
        tk = TakeoverController(svc, ttl_s=60)
        tok = tk.start("alice")
        self.assertTrue(svc._paused)
        self.assertEqual(svc.cancelled, ["t1"])
        with self.assertRaises(PermissionError):
            tk.start("bob")
        tk.command(tok, {"type": "base", "vx": 5.0, "wz": 0.0})
        v = next(x for x in svc.sent if x != "stop")
        self.assertAlmostEqual(v.vx_m_s, MAX_V)
        with self.assertRaises(PermissionError):
            tk.command("forged", {"type": "stop"})
        with self.assertRaises(ValueError):
            tk.command(tok, {"type": "fly"})
        self.assertTrue(tk.end(tok))
        self.assertFalse(svc._paused)
        self.assertFalse(tk.active)


class ExplainNewReasonsTest(unittest.TestCase):
    def test_new_codes(self) -> None:
        # 编号与 test_apps_explain.py / i18n 统一（explain.py 曾有两组冲突的规则，旧的一组已删除）
        cases = {
            "pick_object: ungraspable: material_transparent": "E-MAN-010",
            "pick_object: ungraspable: too_wide_for_gripper": "E-MAN-011",
            "open_part: stalled: drawer_1": "E-MAN-015",
            "press_button: press_failed: timeout": "E-MAN-016",
            "navigate_to: transition: timeout": "E-NAV-006",
        }
        for reason, code in cases.items():
            self.assertEqual(explain(reason).code, code, reason)


if __name__ == "__main__":
    unittest.main()
