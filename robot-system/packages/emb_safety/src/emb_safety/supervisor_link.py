"""安全监督接入主链路（差距 G1）：心跳发送、指令复核包装、进程间传输、独立进程入口。

    ┌────────── 主进程（服务 / 智能体）──────────┐        ┌──── 安全监督进程 ────┐
    │ SupervisedRobot.send_arm_command ──复核──▶ │        │ SafetySupervisor     │
    │ HeartbeatSender（线程，20 Hz）  ──心跳──────┼─UDS──▶ │  心跳看门狗 / 锁存   │
    │ 查询锁存状态 ◀─────────────────────────────┼────────│  （STO 硬线）        │
    └────────────────────────────────────────────┘        └──────────────────────┘

两种部署：
- **进程内**（仿真 / 开发）：`LocalLink` 直接调用同进程里的 `SafetySupervisor`，心跳由独立线程发，
  主业务线程卡住时心跳线程仍在——所以进程内模式只能防"业务线程卡住"，防不了整个进程崩溃；
- **独立进程**（真机）：`UdsLink` 通过 Unix 域套接字（数据报）发心跳与查询，监督进程独立运行
  `python -m emb_safety.supervisor_link --socket /run/emb/safety.sock`，主进程崩溃 → 心跳停 → 监督触发保持 / STO。

心跳由**业务循环驱动**（`beat()` 在每次控制周期 / 技能边界调用），发送线程只负责转发最近一次业务心跳：
业务卡住 → 序号不再增长 → 监督进程看到的心跳序号不变 → 超时锁存。这是和"单纯定时发心跳"的关键区别。
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from emb_core.log import get_logger
from emb_safety.supervisor import SafetySupervisor, SupervisorConfig

_log = get_logger(__name__)


class Link(Protocol):
    def heartbeat(self, seq: int) -> None: ...
    def check_joint(self, arm: str, q: Sequence[float]) -> tuple[bool, str]: ...
    def joint_state(self, arm: str, q: Sequence[float]) -> None: ...
    def latched(self) -> tuple[bool, tuple[str, ...]]: ...


class LocalLink:
    """进程内链路（仿真 / 开发）。"""

    def __init__(self, supervisor: SafetySupervisor, clock: Any = time.monotonic) -> None:
        self.sup = supervisor
        self.clock = clock

    def heartbeat(self, seq: int) -> None:
        self.sup.on_heartbeat(seq, self.clock())

    def check_joint(self, arm: str, q: Sequence[float]) -> tuple[bool, str]:
        return self.sup.check_joint_command(arm, q)

    def joint_state(self, arm: str, q: Sequence[float]) -> None:
        self.sup.on_joint_state(arm, q)

    def latched(self) -> tuple[bool, tuple[str, ...]]:
        return self.sup.state.latched, self.sup.state.reasons


class UdsLink:
    """Unix 域数据报套接字链路（真机）。每条请求一个 JSON 数据报；查询类请求等待回复（超时视为锁存）。"""

    def __init__(self, path: str, timeout_s: float = 0.05) -> None:
        self.path = path
        self.timeout_s = float(timeout_s)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._me = f"{path}.client.{os.getpid()}"
        if os.path.exists(self._me):
            os.unlink(self._me)
        self._sock.bind(self._me)
        self._sock.settimeout(self.timeout_s)
        self._lock = threading.Lock()

    def _send(self, msg: Mapping[str, Any], reply: bool) -> dict[str, Any] | None:
        data = json.dumps(msg).encode()
        with self._lock:
            try:
                self._sock.sendto(data, self.path)
                if not reply:
                    return None
                raw, _ = self._sock.recvfrom(4096)
                return dict(json.loads(raw.decode()))
            except (OSError, ValueError):
                return {"ok": False, "reason": "supervisor_unreachable", "latched": True}

    def heartbeat(self, seq: int) -> None:
        self._send({"op": "hb", "seq": seq}, reply=False)

    def check_joint(self, arm: str, q: Sequence[float]) -> tuple[bool, str]:
        r = self._send({"op": "check", "arm": arm, "q": [float(v) for v in q]}, reply=True) or {}
        return bool(r.get("ok", False)), str(r.get("reason", ""))

    def joint_state(self, arm: str, q: Sequence[float]) -> None:
        self._send({"op": "state", "arm": arm, "q": [float(v) for v in q]}, reply=False)

    def latched(self) -> tuple[bool, tuple[str, ...]]:
        r = self._send({"op": "status"}, reply=True) or {}
        return bool(r.get("latched", True)), tuple(r.get("reasons", ("supervisor_unreachable",)))

    def close(self) -> None:
        self._sock.close()
        if os.path.exists(self._me):
            os.unlink(self._me)


class HeartbeatSender:
    """把业务心跳（`beat()`）以固定频率转发给监督方。业务不调用 `beat()` → 序号停止增长 → 监督超时。"""

    def __init__(self, link: Link, rate_hz: float = 20.0) -> None:
        self.link = link
        self.period = 1.0 / float(rate_hz)
        self._seq = 0
        self._sent = -1
        self._stop = threading.Event()
        self._th: threading.Thread | None = None

    def beat(self) -> None:
        self._seq += 1

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            if self._seq != self._sent:
                self._sent = self._seq
                try:
                    self.link.heartbeat(self._seq)
                except Exception:
                    _log.exception("心跳发送失败")

    def start(self) -> None:
        if self._th is None:
            self._th = threading.Thread(target=self._run, name="safety-heartbeat", daemon=True)
            self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)


class SupervisedRobot:
    """把 `Robot` 包一层：每条机械臂指令先经监督方复核（独立于安全链的第二道检查），并驱动业务心跳。

    复核不通过 → 丢弃这条指令、改发保持指令（hold），并计数；监督方锁存 → 所有指令都改为保持。
    其他属性 / 方法透传给内部机器人。
    """

    def __init__(self, robot: Any, link: Link, heartbeat: HeartbeatSender | None = None) -> None:
        self._robot = robot
        self._link = link
        self._hb = heartbeat
        self.rejected = 0
        self.last_reason = ""

    def __getattr__(self, item: str) -> Any:
        return getattr(self._robot, item)

    @property
    def inner(self) -> Any:
        return self._robot

    def read_observation(self) -> Any:
        obs = self._robot.read_observation()
        if self._hb is not None:
            self._hb.beat()
        for arm, js in getattr(obs, "joints", {}).items():
            try:
                self._link.joint_state(arm, list(js.position_rad))
            except Exception:
                pass
        return obs

    def send_arm_command(self, arm: str, cmd: Any) -> None:
        from emb_core.types import JointCommand

        if getattr(cmd, "hold", False):
            self._robot.send_arm_command(arm, cmd)
            return
        ok, why = self._link.check_joint(arm, list(cmd.position_rad))
        if ok:
            self._robot.send_arm_command(arm, cmd)
            return
        self.rejected += 1
        self.last_reason = why
        state = self._robot.arms[arm].read_state()
        self._robot.send_arm_command(
            arm,
            JointCommand(
                position_rad=state.position_rad, stamp_s=getattr(cmd, "stamp_s", 0.0), hold=True
            ),
        )


def config_from_safety(
    safety: Mapping[str, Any], period_s: float = 1.0 / 30.0, **kw: Any
) -> SupervisorConfig:
    """由各臂安全链（emb_safety.chain.SafetyChain）生成监督方的独立限位（略放宽 0.02 rad，
    避免与安全链的裁剪边界重合导致正常指令被监督拒绝）。"""
    lo: dict[str, list[float]] = {}
    hi: dict[str, list[float]] = {}
    step: dict[str, list[float]] = {}
    for arm, chain in safety.items():
        lim = getattr(chain, "joint_limits", None)
        if lim is not None:
            lo[arm] = [float(v) - 0.02 for v in lim[0]]
            hi[arm] = [float(v) + 0.02 for v in lim[1]]
        vmax = getattr(chain, "max_rad_s", None)
        if vmax is not None:
            step[arm] = [float(v) * period_s * 1.5 for v in vmax]
    return SupervisorConfig(joint_lower_rad=lo, joint_upper_rad=hi, joint_max_step_rad=step, **kw)


# ---------------------------------------------------------------- 独立进程入口


def serve(
    path: str, cfg: SupervisorConfig, reset_token: str = ""
) -> None:  # pragma: no cover - 进程入口
    if os.path.exists(path):
        os.unlink(path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.bind(path)
    os.chmod(path, 0o660)
    sock.settimeout(1.0 / cfg.rate_hz)
    sup = SafetySupervisor(
        cfg,
        sto=lambda: _log.error("安全监督：STO（真机上拉低驱动器使能）"),
        reset_token=reset_token,
    )
    _log.info("安全监督进程已启动", extra={"fields": {"socket": path}})
    while True:
        now = time.monotonic()
        sup.step(now)
        try:
            raw, addr = sock.recvfrom(65536)
        except TimeoutError:
            continue
        except OSError:
            continue
        try:
            m = json.loads(raw.decode())
        except ValueError:
            continue
        op = m.get("op")
        if op == "hb":
            sup.on_heartbeat(int(m.get("seq", -1)), time.monotonic())
        elif op == "state":
            sup.on_joint_state(str(m["arm"]), m["q"])
        elif op == "check":
            ok, why = sup.check_joint_command(str(m["arm"]), m["q"])
            sock.sendto(json.dumps({"ok": ok, "reason": why}).encode(), addr)
        elif op == "status":
            sock.sendto(
                json.dumps(
                    {"latched": sup.state.latched, "reasons": list(sup.state.reasons)}
                ).encode(),
                addr,
            )
        elif op == "reset":
            ok = sup.reset(str(m.get("token", "")), time.monotonic())
            sock.sendto(json.dumps({"ok": ok}).encode(), addr)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - 进程入口
    ap = argparse.ArgumentParser(description="安全监督进程（与业务进程隔离）")
    ap.add_argument("--socket", default="/run/emb/safety.sock")
    ap.add_argument("--heartbeat-timeout", type=float, default=0.25)
    ap.add_argument("--token-env", default="EMB_SAFETY_RESET_TOKEN")
    a = ap.parse_args(argv)
    serve(
        a.socket,
        SupervisorConfig(heartbeat_timeout_s=a.heartbeat_timeout),
        os.environ.get(a.token_env, ""),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
