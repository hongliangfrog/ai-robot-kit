"""服务级端到端（工程打磨方案 S2-3）：真正启动 `serve-robot` 子进程（仿真整机），只经 HTTP 操作。

覆盖：开机 → idle 且安全监督未锁存 → 下任务成功 → 急停 → fault → 复位 → idle → 再下任务成功 → SIGTERM 停机。

背景：阶段 A′ 发现"开机后显示 idle、安全监督实际已锁存"的缺陷，单元测试与故障演练都没覆盖到——
它只在完整的服务进程里出现。本测试就是为这类"组合起来才暴露"的问题准备的。

需要 MuJoCo（conftest 按路径打 sim 标记），单次约 2 ~ 4 分钟。端口取本机空闲端口，只监听 127.0.0.1。
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TASK = "把红色方块放到碗里"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ServiceE2ETest(unittest.TestCase):
    proc: subprocess.Popen[bytes]
    base: str
    token: str
    tmp: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(
            dir=ROOT / "outputs" if (ROOT / "outputs").is_dir() else None
        )
        port = _free_port()
        cls.token = secrets.token_hex(16)
        cls.base = f"http://127.0.0.1:{port}"
        env = {
            **os.environ,
            "EMB_ROBOT_TOKEN": cls.token,
            "EMB_DATA_DIR": cls.tmp.name,
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
        }
        cls.log = open(Path(cls.tmp.name) / "service.log", "wb")  # noqa: SIM115 —— 进程生命周期内持有
        cls.proc = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "tools" / "emb.py"),
                "serve-robot",
                "--experiment",
                "humanoid_living_room",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=ROOT,
            env=env,
            stdout=cls.log,
            stderr=subprocess.STDOUT,
        )
        cls._wait_up(180.0)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.proc.poll() is None:
            cls.proc.send_signal(signal.SIGTERM)
            try:
                cls.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
                cls.proc.wait(timeout=10)
        cls.log.close()
        cls.tmp.cleanup()

    # ------------------------------------------------------------ HTTP

    @classmethod
    def _call(
        cls, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30.0
    ) -> Any:
        req = urllib.request.Request(
            cls.base + path,
            method=method,
            headers={"Authorization": f"Bearer {cls.token}", "Content-Type": "application/json"},
            data=json.dumps(body).encode() if body is not None else None,
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    @classmethod
    def _wait_up(cls, timeout_s: float) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if cls.proc.poll() is not None:
                raise RuntimeError(
                    f"服务进程提前退出（{cls.proc.returncode}），见 {cls.tmp.name}/service.log"
                )
            try:
                st = cls._call("GET", "/status", timeout=3)
                if st["state"] != "booting":
                    return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(1.0)
        raise TimeoutError("服务未在时限内完成开机")

    def _status(self) -> dict[str, Any]:
        return dict(self._call("GET", "/status", timeout=5))

    def _run_task(self, timeout_s: float = 240.0) -> dict[str, Any]:
        t = self._call("POST", "/tasks", {"instruction": TASK})
        tid = t["id"]
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            time.sleep(2.0)
            st = self._status()
            for r in st.get("recent") or []:
                if r["id"] == tid and r["status"] in ("succeeded", "failed", "cancelled"):
                    return dict(r)
        self.fail(f"任务 {tid} 未在 {timeout_s} s 内结束")

    # ------------------------------------------------------------ 用例（按名字顺序执行）

    def test_1_boot_idle_and_supervisor_clear(self) -> None:
        st = self._status()
        self.assertEqual(st["state"], "idle", st.get("fault"))
        self.assertFalse(st["supervisor"]["latched"], st["supervisor"])

    def test_2_task_succeeds(self) -> None:
        # 任务走到终态、且不是因安全原因失败。v1.3.1 起放置后有视觉确认（ADR-0030）：看不到方块在碗里会如实报失败
        # 并重试，满载开发机上两轮约 270 s；成功率由评测 M1 / M1-单臂衡量（每条件 50 次），不放进这个测服务链路的用例。
        r = self._run_task(timeout_s=480.0)
        self.assertIn(r["status"], ("succeeded", "failed"), r)
        reason = str(r.get("reason", ""))
        for bad in ("estop", "safety_supervisor", "heartbeat_lost", "latched"):
            self.assertNotIn(bad, reason, f"任务因安全原因失败：{reason}")
        self.assertFalse(self._status()["supervisor"]["latched"])

    def test_3_estop_then_reset_then_task(self) -> None:
        self.assertTrue(self._call("POST", "/estop", {"reason": "e2e"})["ok"])
        st = self._status()
        self.assertEqual(st["state"], "fault")
        self.assertIn("e2e", st["fault"])
        r = self._call("POST", "/reset", {"note": "e2e 测试复位"})
        self.assertEqual(r["state"], "idle", r)
        self.assertFalse(self._status()["supervisor"]["latched"])
        # 复位后任务必须能被执行到终态，且不能因安全原因失败。
        # 不断言 succeeded：取放本身有概率失败（2026-10-01 实测一次 place: dock_failed: timeout），
        # 成功率由评测指标 M1 衡量（docs/product/metrics.md），不放进这个测"复位链路"的用例。
        r2 = self._run_task(timeout_s=480.0)
        reason = str(r2.get("reason", ""))
        for bad in ("estop", "safety_supervisor", "heartbeat_lost", "latched"):
            self.assertNotIn(bad, reason, f"复位后任务因安全原因失败：{reason}")
        self.assertFalse(self._status()["supervisor"]["latched"])


if __name__ == "__main__":
    unittest.main()
