"""产品待办 2026-09-29（docs/history/product-gap-todo.md）：检查点、资源、隐私、能耗、多语言、机队服务端、教物体、确认。"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import numpy as np


class CheckpointTest(unittest.TestCase):
    def test_write_recover_clear(self) -> None:
        from emb_apps.checkpoint import Checkpoint

        with tempfile.TemporaryDirectory() as d:
            cp = Checkpoint(Path(d) / "cp.json")
            self.assertIsNone(cp.recover())
            cp.write("t1", "把杯子放到柜台上", 2, "place_on", {"left": "obj_1", "right": None})
            rec = cp.recover()
            assert rec is not None
            self.assertEqual(rec.holding, {"left": "obj_1"})
            self.assertIn("手里可能拿着", rec.advice)
            cp.clear()
            self.assertIsNone(cp.recover())

    def test_corrupt_file_is_ignored(self) -> None:
        from emb_apps.checkpoint import Checkpoint

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cp.json"
            p.write_text("{半个", encoding="utf-8")
            self.assertIsNone(Checkpoint(p).recover())
            self.assertFalse(p.exists())


class ResourcesTest(unittest.TestCase):
    def test_thresholds_and_cleanup_hook(self) -> None:
        from emb_apps.resources import ResourceMonitor

        called = []
        th = threading.Thread(target=lambda: None, name="dead")
        th.start()
        th.join()
        with tempfile.TemporaryDirectory() as d:
            m = ResourceMonitor(
                d,
                threads=[th],
                on_disk_low=lambda: called.append(1),
                disk_free_mb=lambda p: 200.0,
                mem_mb=lambda: 100.0,
                temp_c=lambda: 95.0,
                load=lambda: 0.2,
            )
            issues = m.check()
        sev = sorted((i["severity"], i["message"][:4]) for i in issues)
        self.assertIn("critical", [s for s, _ in sev])
        self.assertEqual(called, [1])
        self.assertTrue(any("线程" in i["message"] for i in issues))
        self.assertTrue(any("温度" in i["message"] for i in issues))


class RetentionTest(unittest.TestCase):
    def test_age_quota_keep_min(self) -> None:
        from emb_data.retention import Rule, apply_rules

        with tempfile.TemporaryDirectory() as d:
            logs = Path(d) / "robot_logs"
            logs.mkdir()
            now = time.time()
            for i in range(6):
                p = logs / f"{i}.jsonl"
                p.write_bytes(b"x" * 1000)
                t = now - i * 86400 * 10
                import os

                os.utime(p, (t, t))
            # 文件年龄 0 / 10 / 20 / 30 / 40 / 50 天；max_age = 25 天 → 3、4、5 超龄；keep_min = 2 保护 0、1；
            # 2 号（20 天）既不超龄也在配额内，应保留
            removed = apply_rules(d, [Rule("robot_logs", 25, 100, 2)], now, free_mb=lambda p: 1e6)
            left = sorted(p.name for p in logs.iterdir())
            self.assertEqual(left, ["0.jsonl", "1.jsonl", "2.jsonl"])
            self.assertEqual(len(removed), 3)
            # 年龄阈值收紧到 5 天：1、2 号都超龄，但 keep_min = 2 仍保护最新的两个（0、1）
            removed = apply_rules(d, [Rule("robot_logs", 5, 100, 2)], now, free_mb=lambda p: 1e6)
            self.assertEqual(sorted(p.name for p in logs.iterdir()), ["0.jsonl", "1.jsonl"])
            self.assertEqual(len(removed), 1)
            # 越界路径不会被处理
            self.assertEqual(
                apply_rules(d, [Rule("../..", 0, 0, 0)], now, free_mb=lambda p: 1e6), []
            )


class PrivacyTest(unittest.TestCase):
    def test_modes_zones_export_delete(self) -> None:
        from emb_apps.privacy import PrivacyGuard, delete_personal_data, export_personal_data
        from emb_mapping.zones import Zone, ZoneSet

        with tempfile.TemporaryDirectory() as d:
            zs = ZoneSet()
            zs.add(Zone("bed", "privacy", [(0, 0), (2, 0), (2, 2), (0, 2)]))
            events = []
            g = PrivacyGuard(Path(d) / "p.json", zs, on_change=events.append)
            self.assertTrue(g.allow_image_storage((5.0, 5.0)))
            self.assertFalse(g.allow_image_storage((1.0, 1.0)))  # 隐私区
            g.set_mode("no_images")
            self.assertFalse(g.allow_image_storage((5.0, 5.0)))
            self.assertEqual(PrivacyGuard(Path(d) / "p.json").mode, "no_images")  # 持久化
            with self.assertRaises(ValueError):
                g.set_mode("spy")
            self.assertEqual(events, ["no_images"])
            (Path(d) / "robot_logs").mkdir()
            (Path(d) / "robot_logs" / "a.jsonl").write_text("{}", "utf-8")
            (Path(d) / "maps").mkdir()
            (Path(d) / "maps" / "home.pgm").write_text("P5", "utf-8")
            z = export_personal_data(d, Path(d) / "out" / "x.zip")
            self.assertTrue(z.is_file())
            removed = delete_personal_data(d)
            self.assertTrue(any("robot_logs" in r for r in removed))
            self.assertTrue((Path(d) / "maps" / "home.pgm").is_file())  # 地图保留


class EnergyTest(unittest.TestCase):
    def test_learns_and_decides(self) -> None:
        from emb_apps.energy import EnergyModel

        with tempfile.TemporaryDirectory() as d:
            m = EnergyModel.load(Path(d) / "e.json")
            true = np.array([0.001, 0.2, 0.5])
            rng = np.random.default_rng(0)
            for _ in range(60):
                x = np.array([rng.uniform(30, 300), rng.uniform(0, 20), rng.integers(0, 4)])
                m.update(float(x[1]), int(x[2]), float(x[0]), float(x @ true))
            self.assertAlmostEqual(float(m.theta[1]), 0.2, delta=0.05)
            self.assertEqual(EnergyModel.load(Path(d) / "e.json").samples, 60)
            self.assertTrue(m.enough(80.0, 5.0, 10.0))
            self.assertFalse(m.enough(15.0, 8.0, 10.0))
            m.update(1.0, 0, 10.0, -5.0)  # 充电中的读数不学习
            self.assertEqual(m.samples, 60)


class I18nTest(unittest.TestCase):
    def test_every_error_code_has_english(self) -> None:
        from emb_apps.explain import catalog, explain
        from emb_apps.i18n import EN_ERRORS, localize_explanation, pick_lang, t

        missing = [c["code"] for c in catalog() if c["code"] not in EN_ERRORS]
        self.assertEqual(missing, [])
        ex = localize_explanation(explain("pick: grasp_missed").to_dict(), "en")
        self.assertEqual(ex["title"], "Grasp missed")
        self.assertEqual(pick_lang("en-US,en;q=0.9"), "en")
        self.assertEqual(pick_lang("fr"), "zh")
        self.assertEqual(t("failed", "en", title="X"), "Could not finish: X. ")


class FleetServerTest(unittest.TestCase):
    def test_register_heartbeat_rollout_halt(self) -> None:
        from emb_apps.fleet_server import FleetState, bucket

        clock = [1000.0]
        s = FleetState(
            None,
            "admin-token-0123456789",
            "enroll-01",
            offline_s=60,
            halt_rollbacks=1,
            clock=lambda: clock[0],
        )
        with self.assertRaises(PermissionError):
            s.register("r1", "1.0.0", "wrong")
        toks = {f"r{i}": s.register(f"r{i}", "1.0.0", "enroll-01") for i in range(20)}
        s.create_rollout("1.1.0", "https://ota.example.com/1.1.0/manifest.json", 50)
        picked = [rid for rid, tok in toks.items() if s.next_for(tok)]
        self.assertEqual(sorted(picked), sorted(r for r in toks if bucket(r, "1.1.0") < 0.5))
        rid = picked[0]
        s.heartbeat(toks[rid], {"version": "1.1.0", "state": "idle"})
        s.heartbeat(toks[rid], {"version": "1.0.0", "state": "idle"})  # 回滚了
        self.assertTrue(s.active_rollout().paused)  # type: ignore[union-attr]
        self.assertIn("rollout_halted", [a["kind"] for a in s.alerts])
        self.assertIsNone(s.next_for(toks[picked[-1]]))
        clock[0] += 120
        s.sweep_offline()
        self.assertIn("offline", [a["kind"] for a in s.alerts])
        with self.assertRaises(ValueError):
            s.create_rollout("1.2.0", "http://insecure/manifest.json", 10)

    def test_http_roundtrip(self) -> None:
        from emb_apps.fleet_server import FleetState, make_fleet_server

        s = FleetState(None, "admin-token-0123456789", "enroll-01")
        srv = make_fleet_server(s, "127.0.0.1", 0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            req = urllib.request.Request(
                base + "/v1/register",
                json.dumps(
                    {"robot_id": "r1", "version": "1.0.0", "enroll_code": "enroll-01"}
                ).encode(),
                method="POST",
            )
            tok = json.loads(urllib.request.urlopen(req).read())["device_token"]
            req = urllib.request.Request(
                base + "/v1/heartbeat",
                json.dumps({"version": "1.0.0"}).encode(),
                {"Authorization": f"Bearer {tok}"},
                method="POST",
            )
            self.assertEqual(urllib.request.urlopen(req).status, 200)
            req = urllib.request.Request(
                base + "/v1/robots", headers={"Authorization": "Bearer admin-token-0123456789"}
            )
            self.assertEqual(json.loads(urllib.request.urlopen(req).read())[0]["robot_id"], "r1")
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(base + "/v1/robots")
        finally:
            srv.shutdown()
            srv.server_close()


class TeachTest(unittest.TestCase):
    @staticmethod
    def _feat(hue: float, size: float):  # type: ignore[no-untyped-def]
        from emb_mapping.rgbd_detector import Features

        h = np.zeros(12 * 4 + 1)  # rgbd_detector: H_BINS × S_BINS + 灰度
        h[int(hue) * 4] = 1.0
        return Features(h, np.array([size, size * 0.8, size * 0.5]), size * 0.5, 0.8)

    def test_teach_new_object(self) -> None:
        from emb_apps.teach import TeachSession
        from emb_mapping.rgbd_detector import ObjectCatalog

        cat = ObjectCatalog()
        cat.fit([("cup", self._feat(3, 0.08))])
        frame = type("F", (), {"color": np.zeros((100, 100, 3), np.uint8)})()
        cands = [[(self._feat(10, 0.05), None, (40, 40, 60, 60))]]
        t = TeachSession(cat, lambda f: cands[0])
        with self.assertRaises(ValueError):
            t.start("")
        t.start("遥控器")
        self.assertFalse(t.finish()[0])  # 样本不够
        for _ in range(3):
            self.assertTrue(t.capture(frame)[0])
        ok, msg = t.finish()
        self.assertTrue(ok, msg)
        self.assertIn("遥控器", [p.label for p in cat.prototypes])
        self.assertIn("cup", [p.label for p in cat.prototypes])
        # 桌上两个差不多近的东西 → 拒绝
        cands[0] = [
            (self._feat(10, 0.05), None, (40, 40, 60, 60)),
            (self._feat(4, 0.05), None, (45, 45, 62, 62)),
        ]
        t.start("盒子")
        self.assertFalse(t.capture(frame)[0])


class ConfirmationTest(unittest.TestCase):
    def test_dangerous_many_and_announcement(self) -> None:
        from emb_core.interfaces import Plan, PlanStep
        from emb_task.confirmation import decide
        from emb_task.intent import Intent

        objs = [{"id": "o1", "category": "knife"}, {"id": "o2", "category": "cup"}]
        plan = Plan(
            "x",
            (
                PlanStep("navigate_to", {"target": "table"}),
                PlanStep("pick_object", {"object_id": "o1"}),
            ),
        )
        d = decide(Intent("fetch", "刀", ""), plan, objs, names={"o1": "刀"})
        self.assertTrue(d.need_confirm)
        self.assertIn("dangerous:knife", d.reasons)
        self.assertFalse(decide(Intent("fetch", "刀", ""), plan, objs, confirmed=True).need_confirm)
        plan2 = Plan(
            "x",
            (
                PlanStep("navigate_to", {"target": "table"}),
                PlanStep("pick_object", {"object_id": "o2"}),
            ),
        )
        d2 = decide(Intent("move", "杯子", "柜台"), plan2, objs, names={"o2": "绿杯子"})
        self.assertFalse(d2.need_confirm)
        self.assertTrue(d2.announcement.startswith("我先去table"))
        d3 = decide(Intent("move", "杯子", "垃圾桶"), plan2, objs)
        self.assertTrue(d3.need_confirm)


class ConfigStoreTest(unittest.TestCase):
    def test_snapshot_diff_rollback(self) -> None:
        from emb_core.config_store import ConfigStore, diff

        with tempfile.TemporaryDirectory() as d:
            cs = ConfigStore(d)
            v1 = cs.snapshot({"nav": {"max_speed": 0.3}, "api_token": "secret"}, "alice", "初始")
            self.assertEqual(
                cs.snapshot({"nav": {"max_speed": 0.3}, "api_token": "secret"}), v1
            )  # 相同不重复
            v2 = cs.snapshot({"nav": {"max_speed": 0.5}}, "bob", "提速")
            self.assertEqual(len(cs.history()), 2)
            self.assertEqual(cs.get(v1)["api_token"], "***")  # 密钥不落盘
            dd = diff(cs.get(v1), cs.get(v2))
            self.assertEqual(dd["changed"][0][0], "nav.max_speed")
            cs.rollback_to(v1, "alice")
            self.assertEqual(cs.latest(), v1)
            with self.assertRaises(ValueError):
                cs.get("../../etc")


class ZonesTest(unittest.TestCase):
    def test_keepout_raster_and_speed(self) -> None:
        from emb_mapping.occupancy import OccupancyGrid
        from emb_mapping.zones import Zone, ZoneSet

        g = OccupancyGrid.empty([0, 0, 4, 4], 0.1)
        zs = ZoneSet()
        zs.add(Zone("k", "keepout", [(1, 1), (2, 1), (2, 2), (1, 2)]))
        zs.add(Zone("s", "slow", [(3, 0), (4, 0), (4, 4), (3, 4)], speed_scale=0.3))
        out = zs.apply_keepout(g)
        self.assertFalse(out.is_free(1.5, 1.5))  # type: ignore[attr-defined]
        self.assertTrue(g.is_free(1.5, 1.5))  # 原图不变
        self.assertTrue(out.is_free(0.5, 0.5))  # type: ignore[attr-defined]
        inside = zs.apply_keepout(g, (1.5, 1.5))  # 机器人在禁行区里：允许离开
        self.assertTrue(inside.is_free(1.5, 1.5))  # type: ignore[attr-defined]
        self.assertEqual(zs.speed_scale(3.5, 2.0), 0.3)
        self.assertEqual(zs.speed_scale(0.5, 0.5), 1.0)
        with self.assertRaises(ValueError):
            zs.add(Zone("bad", "fly", [(0, 0), (1, 0), (1, 1)]))


class VoiceLanguageTest(unittest.TestCase):
    def test_english_voice_and_localized_tree(self) -> None:
        from emb_apps.explain import explain
        from emb_apps.i18n import localize_tree
        from emb_apps.voice import TextEngine, VoiceAssistant

        tts = TextEngine()
        va = VoiceAssistant(
            lambda s: None, lambda v: None, lambda r: None, tts, wake_words=("robot",), lang="en"
        )
        self.assertEqual(va.on_utterance("robot bring the cup"), "submitted")
        self.assertEqual(tts.spoken[-1], "Got it")
        va.on_result(False, "", explain("pick: grasp_missed").to_dict())
        self.assertTrue(tts.spoken[-1].startswith("Could not finish: Grasp missed"))
        self.assertEqual(va.on_utterance("stop"), "estop")
        tree = {"current": {"explanation": explain("pick: grasp_missed").to_dict()}, "n": 1}
        self.assertEqual(
            localize_tree(tree, "en")["current"]["explanation"]["title"], "Grasp missed"
        )
        self.assertIs(localize_tree(tree, "zh"), tree)


class ArmGuardTest(unittest.TestCase):
    def test_hand_near_arm_slows_all_chains_and_release(self) -> None:
        from types import SimpleNamespace

        from emb_apps.arm_guard import ArmGuard
        from emb_core.geometry import Transform
        from emb_core.types import CameraFrame, CameraIntrinsics
        from emb_safety.arm_zone import ArmZoneConfig

        calls: list[tuple[float, str]] = []

        class Chain:
            def set_speed_scale(self, s: float, source: str = "runtime") -> None:
                calls.append((s, source))

        # 相机在 (0.3, 0, 1.6) 竖直向下；画面中央有一只"手"在 TCP 上方约 5 cm
        k = CameraIntrinsics(width=80, height=80, fx=100.0, fy=100.0, cx=40.0, cy=40.0)
        depth = np.full((80, 80), 3.0, np.float32)  # 远处（超出 max_range，忽略）
        depth[30:50, 30:50] = 0.65  # z = 1.6 − 0.65 = 0.95
        frame = CameraFrame(np.zeros((80, 80, 3), np.uint8), 0.0, depth_m=depth, intrinsics=k)
        T = Transform(
            np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]), np.array([0.3, 0.0, 1.6])
        )
        chain = SimpleNamespace(tcp_position_m=lambda q: np.array([0.0, 0.0, 0.0]))
        model = SimpleNamespace(n_chain=0, chain=chain)
        T_arm = np.eye(4)
        T_arm[:3, 3] = [0.3, 0.0, 0.9]
        manip = SimpleNamespace(arms={"left": model}, arm_frame=lambda a: T_arm)
        obs = SimpleNamespace(joint=lambda a: SimpleNamespace(position_rad=np.zeros(1)))
        robot = SimpleNamespace(
            cameras={"head": SimpleNamespace(read=lambda: frame)}, read_observation=lambda: obs
        )
        agent = SimpleNamespace(
            session=SimpleNamespace(robot=robot, safety={"left": Chain(), "right": Chain()}),
            manip=manip,
            frames=object(),
            T_world_cam=lambda: T,
            say=lambda s: None,
        )
        g = ArmGuard(agent, ArmZoneConfig(min_points=5, self_radius_m=0.01), stride=2)
        s = g.step()
        self.assertLess(s, 1.0)
        self.assertEqual({src for _, src in calls}, {"arm_zone"})
        self.assertEqual(len([c for c in calls if c[1] == "arm_zone"]), 2)  # 两条手臂都降速
        g.release()
        self.assertEqual(calls[-1], (1.0, "arm_zone"))


class PermissionsTest(unittest.TestCase):
    def test_new_routes_have_roles(self) -> None:
        from emb_apps.accounts import required_role

        self.assertEqual(required_role("POST", "/privacy/delete"), "admin")
        self.assertEqual(required_role("DELETE", "/zones/abc"), "operator")
        self.assertEqual(required_role("GET", "/config/0123456789ab"), "admin")
        self.assertEqual(required_role("POST", "/teach/capture"), "operator")
        self.assertEqual(required_role("GET", "/never/registered"), "admin")


if __name__ == "__main__":
    unittest.main()
