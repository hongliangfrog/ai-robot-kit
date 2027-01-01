"""远程接管（能力盘点 §不具备 7：失败到最后只能"请工程师"）。

操作员在控制台（本机 / 内网 / VPN）接管机器人：
- `TakeoverController.start(operator)`：暂停任务队列、让当前任务在技能边界停下（取消令牌），
  返回一次性接管令牌（`fleet.TakeoverSession`，5 分钟有效、可续期、同时只允许一个接管者）；
  机器人播报"工程师正在远程操作"；
- `command(token, cmd)`：
  - `{"type": "base", "vx", "vy", "wz"}`：底盘速度（**经过底盘安全链**，另外限幅 0.2 m/s、0.6 rad/s）；
    指令 0.5 s 内不续发自动停车（死人开关：网断了机器人不会一直走）；
  - `{"type": "arm_delta", "arm", "dx", "dy", "dz"}`：末端小步平移（≤ 2 cm / 次，IK + 手臂安全链）；
  - `{"type": "arm_twist", "arm", "vx", "vy", "vz", "duration_s"}`：末端速度遥操作（笛卡尔伺服：≤ 5 cm/s，
    每条指令最多 0.5 s，奇异 / 限位附近自动减速停止，返回 `servo_status`）；
  - `{"type": "gripper", "arm", "open": 0..1}`；
  - `{"type": "stow"}`、`{"type": "stop"}`；
- `end(token)`：停车、手臂收拢，恢复队列（任务不会自动重试，由操作员决定）；
- 所有指令写遥测（`takeover` 事件），接管结束后自动生成数据引擎样本（`source=takeover`），进入数据飞轮。

接管期间自动任务、例行任务、回充都暂停；急停仍然有效且优先。
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from emb_apps.fleet import TakeoverSession
from emb_core.types import BaseVelocity

MAX_V, MAX_W, MAX_STEP_M = 0.2, 0.6, 0.02
MAX_TWIST, SERVO_MAX_S = 0.05, 0.5  # 末端速度遥操作：≤ 5 cm/s，每条指令最多执行 0.5 s（死人开关）
DEADMAN_S = 0.5


class TakeoverController:
    def __init__(
        self, service: Any, ttl_s: float = 300.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.service = service
        self.session = TakeoverSession(ttl_s, clock)
        self.clock = clock
        self._last_base_cmd = 0.0
        self._lock = threading.Lock()
        self._watch: threading.Thread | None = None
        self.log: list[dict[str, Any]] = []
        self._was_paused = False
        self._servos: dict[str, Any] = {}  # 手臂 → emb_skills.servo.CartesianServo

    @property
    def active(self) -> bool:
        return self.session.active

    def _agent(self) -> Any:
        return self.service.agent

    def _emit(self, **kw: Any) -> None:
        e = {"t": round(time.time(), 3), **kw}
        self.log.append(e)
        del self.log[:-2000]
        try:
            self._agent().emit("takeover", **kw)
        except Exception:
            pass

    def start(self, operator: str) -> str:
        with self._lock:
            tok = self.session.start(operator)
            self._was_paused = bool(getattr(self.service, "_paused", False))
            self.service.pause()
            cur = getattr(self.service, "current", None)
            if cur is not None:
                self.service.cancel(cur.id)
            self._last_base_cmd = self.clock()
        self._emit(event="start", operator=operator)
        try:
            self._agent().say("工程师正在远程操作，请注意")
        except Exception:
            pass
        self._watch = threading.Thread(target=self._deadman, name="takeover-deadman", daemon=True)
        self._watch.start()
        return tok

    def _deadman(self) -> None:
        stopped = True
        while self.session.active:
            time.sleep(0.1)
            if self.clock() - self._last_base_cmd > DEADMAN_S and not stopped:
                self._stop_base()
                stopped = True
            elif self.clock() - self._last_base_cmd <= DEADMAN_S:
                stopped = False
        self._stop_base()

    def _stop_base(self) -> None:
        base = self._agent().session.robot.base
        if base is not None:
            try:
                base.stop()
            except Exception:
                pass

    def command(self, token: str, cmd: Mapping[str, Any]) -> dict[str, Any]:
        if not self.session.check(token):
            raise PermissionError("接管会话无效或已过期")
        self.session.extend(token)
        kind = str(cmd.get("type", ""))
        a = self._agent()
        out: dict[str, Any] = {"ok": True}
        if kind == "base":
            vx = float(np.clip(float(cmd.get("vx", 0.0)), -MAX_V, MAX_V))
            vy = float(np.clip(float(cmd.get("vy", 0.0)), -MAX_V, MAX_V))
            wz = float(np.clip(float(cmd.get("wz", 0.0)), -MAX_W, MAX_W))
            if not all(math.isfinite(v) for v in (vx, vy, wz)):
                raise ValueError("速度必须是有限数")
            base = a.session.robot.base
            if base is None:
                raise ValueError("没有底盘")
            base.send_velocity(
                BaseVelocity(vx, vy, wz, a.session.clock.now_s())
            )  # SafeBase：底盘安全链
            self._last_base_cmd = self.clock()
        elif kind == "arm_delta":
            arm = str(cmd["arm"])
            d = np.array(
                [float(cmd.get("dx", 0)), float(cmd.get("dy", 0)), float(cmd.get("dz", 0))]
            )
            n = float(np.linalg.norm(d))
            if not math.isfinite(n):
                raise ValueError("位移必须是有限数")
            if n > MAX_STEP_M:
                d *= MAX_STEP_M / n
            out["result"] = self._arm_delta(arm, d)
        elif kind == "arm_twist":
            arm = str(cmd["arm"])
            tw = np.array(
                [float(cmd.get("vx", 0)), float(cmd.get("vy", 0)), float(cmd.get("vz", 0))]
            )
            if not np.all(np.isfinite(tw)):
                raise ValueError("速度必须是有限数")
            dur = float(np.clip(float(cmd.get("duration_s", 0.2)), 0.02, SERVO_MAX_S))
            out["result"], out["servo_status"] = self._arm_twist(arm, tw, dur)
        elif kind == "gripper":
            arm = str(cmd["arm"])
            out["result"] = self._gripper(
                arm, float(np.clip(float(cmd.get("open", 1.0)), 0.0, 1.0))
            )
        elif kind == "stow":
            out["result"] = a.manip.stow().reason
        elif kind == "stop":
            self._stop_base()
        else:
            raise ValueError(f"未知接管指令 {kind!r}")
        self._emit(event="cmd", cmd=dict(cmd))
        return out

    def _arm_delta(self, arm: str, d_world: np.ndarray) -> str:
        from emb_skills.manipulation import ArmPlanner

        m = self._agent().manip
        if arm not in m.arms:
            raise ValueError(f"没有手臂 {arm}")
        q0 = m._current()[arm]
        model = m.arms[arm]
        tcp_base = model.chain.tcp_position_m(q0[: model.n_chain])
        T = np.asarray(m.arm_frame(arm))
        tcp_w = (T @ np.append(tcp_base, 1.0))[:3]
        pl = ArmPlanner(model, m.cfg.dt_s, 0.05, m.cfg.gripper_time_s)
        seg = pl.cartesian(m._hold_target(arm, q0), m._to_base(arm, tcp_w + d_world))
        return str(m._run(arm, [seg]).reason)

    def _arm_twist(self, arm: str, twist_world: np.ndarray, duration_s: float) -> tuple[str, str]:
        """末端速度遥操作（笛卡尔伺服，`emb_skills.servo`）：世界系速度 → 基座系 → 逐周期 DLS 关节增量，
        靠近奇异 / 关节限位自动减速或停止；生成的关节轨迹经手臂安全链执行。"""
        from emb_skills.servo import CartesianServo, ServoConfig

        m = self._agent().manip
        if arm not in m.arms:
            raise ValueError(f"没有手臂 {arm}")
        model = m.arms[arm]
        n = model.n_chain
        R = np.asarray(m.arm_frame(arm))[:3, :3]
        tw_base = R.T @ twist_world  # 速度是方向量：只转旋转部分
        sv = self._servos.get(arm)
        if sv is None:
            sv = CartesianServo(
                model.chain,
                model.lower_rad[:n],
                model.upper_rad[:n],
                ServoConfig(max_linear=MAX_TWIST),
            )
            self._servos[arm] = sv
        q0 = m._hold_target(arm, m._current()[arm])
        dt = m.cfg.dt_s
        rows, q, status = [], q0.copy(), "ok"
        for _ in range(max(1, int(round(duration_s / dt)))):
            qn, status = sv.step(q[:n], tw_base, dt)
            if status in ("singular", "timeout"):
                break
            q = q.copy()
            q[:n] = qn
            rows.append(q)
        if not rows:
            return "no_motion", status
        return str(m._run(arm, [np.asarray(rows)]).reason), status

    def _gripper(self, arm: str, opening: float) -> str:
        from emb_skills.manipulation import ArmPlanner

        m = self._agent().manip
        if arm not in m.arms:
            raise ValueError(f"没有手臂 {arm}")
        q0 = m._current()[arm]
        pl = ArmPlanner(m.arms[arm], m.cfg.dt_s, m.cfg.max_speed_m_s, m.cfg.gripper_time_s)
        r = m._run(arm, [pl.gripper(q0, opening)])
        if opening > 0.5:
            m.holding[arm] = None
        return str(r.reason)

    def end(self, token: str) -> bool:
        if not self.session.check(token):
            return False
        op = self.session.operator
        self._stop_base()
        try:
            self._agent().manip.stow()
        except Exception:
            pass
        self.session.end(token)
        self._emit(
            event="end", operator=op, commands=sum(1 for e in self.log if e.get("event") == "cmd")
        )
        if not self._was_paused:
            self.service.resume()
        self._ingest(op or "")
        return True

    def _ingest(self, operator: str) -> None:
        """接管片段落盘并进入数据引擎（source=takeover）：之后专门在这些情况上训练 / 修复。"""
        g = getattr(self._agent(), "generalist", None)
        de = getattr(g, "data_engine", None)
        if de is None:
            return
        try:
            import json
            from pathlib import Path

            from emb_data.data_engine import Sample

            out = (
                Path(de.index).parent / "takeovers" / f"{int(time.time())}_{operator or 'op'}.jsonl"
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as f:
                for e in self.log:
                    f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
            self.log.clear()
            de.ingest(
                Sample(
                    source="takeover",
                    skill="takeover",
                    path=str(out),
                    stamp_s=time.time(),
                    tags=(f"operator:{operator}",),
                )
            )
        except Exception:
            pass
