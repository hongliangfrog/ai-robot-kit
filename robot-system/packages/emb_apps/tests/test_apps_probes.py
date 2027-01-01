"""迭代 v46：就绪判定（替身服务，不起 HTTP）。"""

from __future__ import annotations

import unittest


def _svc(**kw):  # type: ignore[no-untyped-def]
    from emb_apps.robot_service import HealthIssue, RobotService, RobotState

    s = RobotService.__new__(RobotService)
    s.state = kw.get("state", RobotState.IDLE)
    s.issues = [HealthIssue(sev, "x", "m") for sev in kw.get("issues", [])]
    s.supervisor_status_fn = kw.get("sup")
    return s


class ReadinessTest(unittest.TestCase):
    def test_states(self) -> None:
        from emb_apps.robot_service import RobotState

        self.assertEqual(_svc().readiness(), (True, "ok"))
        self.assertEqual(_svc(state=RobotState.BOOTING).readiness(), (False, "booting"))
        self.assertEqual(_svc(state=RobotState.FAULT).readiness(), (False, "fault"))
        self.assertEqual(_svc(state=RobotState.WORKING).readiness(), (True, "ok"))

    def test_issues_and_supervisor(self) -> None:
        self.assertEqual(_svc(issues=["warning"]).readiness(), (True, "ok"))
        self.assertEqual(_svc(issues=["critical"]).readiness(), (False, "critical_issue"))
        self.assertEqual(
            _svc(sup=lambda: {"latched": True}).readiness(), (False, "supervisor_latched")
        )
        self.assertEqual(_svc(sup=lambda: {"mode": "off"}).readiness(), (True, "ok"))

    def test_probe_paths_exempt_from_rate_limit(self) -> None:
        from emb_apps.ratelimit import EXEMPT

        self.assertIn("/healthz", EXEMPT)
        self.assertIn("/readyz", EXEMPT)


if __name__ == "__main__":
    unittest.main()
