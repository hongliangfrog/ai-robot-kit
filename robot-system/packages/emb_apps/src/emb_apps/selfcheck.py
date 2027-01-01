"""真机自检（方案 6.4.6）：每次实验前运行。

检查项：
1. 所有设备能连接；
2. 每个机械臂能连续读取状态，读取频率达到 `min_rate_hz`，当前位置在安全限位内；
3. 每个相机能连续取帧，帧率达到 `min_fps`，图像不是全黑 / 全白；
4. 底盘能读取状态；
5. 标定文件存在，并记录内容哈希（写入实验记录）。

自检**不下发任何运动指令**。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.interfaces import Robot
from emb_data.episode import file_digest
from emb_safety.chain import SafetyChain
from emb_safety.filters import JointLimitFilter


@dataclass
class CheckItem:
    name: str
    ok: bool
    detail: str


@dataclass
class SelfCheckReport:
    items: list[CheckItem] = field(default_factory=list)
    calibration: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(i.ok for i in self.items)

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.items.append(CheckItem(name, ok, detail))

    def render(self) -> str:
        lines = [f"{'通过' if i.ok else '失败'}  {i.name}：{i.detail}" for i in self.items]
        lines += [f"标定文件 {k}：{v}" for k, v in self.calibration.items()]
        lines.append("自检通过" if self.ok else "自检未通过：不要运行策略")
        return "\n".join(lines)


def run_self_check(
    robot: Robot,
    safety: dict[str, SafetyChain],
    calib_files: list[Path] | None = None,
    samples: int = 30,
    min_rate_hz: float = 30.0,
    min_fps: float = 25.0,
    fps_by_stamp: bool = False,
) -> SelfCheckReport:
    """`fps_by_stamp`（真机用，ADR-0030）：相机帧率按 1 s 内**不同时间戳的帧数**算。真机相机驱动（RealSense）的
    `read()` 返回后台线程的最新帧、不阻塞，按"读取次数 / 用时"算会得到几千 fps，掩盖 USB 2.0 下降到 15 fps 这类问题。
    仿真相机每次读取都渲染一帧、时间戳是仿真时钟，保持按读取次数计。"""
    rep = SelfCheckReport()
    try:
        robot.connect()
        rep.add("连接", True, "全部设备已连接")
    except Exception as exc:
        rep.add("连接", False, f"{type(exc).__name__}: {exc}")
        return rep
    try:
        for name, arm in robot.arms.items():
            t0 = time.perf_counter()
            states = [arm.read_state() for _ in range(samples)]
            rate = samples / max(time.perf_counter() - t0, 1e-9)
            rep.add(
                f"机械臂 {name} 读取频率",
                rate >= min_rate_hz,
                f"{rate:.0f} Hz（要求 ≥ {min_rate_hz:.0f}）",
            )
            q = np.asarray(states[-1].position_rad)
            limit = next((f for f in safety[name].filters if isinstance(f, JointLimitFilter)), None)
            if limit is None:
                rep.add(f"机械臂 {name} 限位", False, "安全链中没有关节限位过滤器")
            else:
                inside = bool(np.all(q >= limit.lower_rad) and np.all(q <= limit.upper_rad))
                rep.add(
                    f"机械臂 {name} 当前位置",
                    inside,
                    "在限位内" if inside else f"超出限位：{np.round(q, 3)}",
                )
            if states[-1].effort_nm is not None:
                peak = float(np.max(np.abs(states[-1].effort_nm)))
                rep.add(f"机械臂 {name} 负载", True, f"最大 |effort| {peak:.2f}")
            check_telemetry = getattr(arm, "check_telemetry", None)
            if callable(check_telemetry):
                problems = check_telemetry()
                rep.add(f"机械臂 {name} 温度 / 电压", not problems, "；".join(problems) or "正常")
        for name, cam in robot.cameras.items():
            t0 = time.perf_counter()
            if fps_by_stamp:
                frames, stamps = [], set()
                while time.perf_counter() - t0 < 1.0:
                    frame = cam.read()
                    if frame.stamp_s not in stamps:
                        stamps.add(frame.stamp_s)
                        frames.append(frame)
                    time.sleep(0.002)
                ts = sorted(stamps)
                fps = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-9) if len(ts) > 1 else 0.0
            else:
                frames = [cam.read() for _ in range(samples)]
                fps = samples / max(time.perf_counter() - t0, 1e-9)
            rep.add(f"相机 {name} 帧率", fps >= min_fps, f"{fps:.1f} fps（要求 ≥ {min_fps:.0f}）")
            mean = float(np.mean(frames[-1].color))
            rep.add(f"相机 {name} 图像", 5.0 < mean < 250.0, f"平均亮度 {mean:.0f}")
        if robot.base is not None:
            st = robot.base.read_state()
            rep.add(
                "底盘", True, f"位姿 ({st.pose.x_m:.2f}, {st.pose.y_m:.2f}, {st.pose.yaw_rad:.2f})"
            )
        for f in calib_files or []:
            if f.is_file():
                rep.calibration[f.name] = file_digest(f)
            else:
                rep.add(f"标定文件 {f.name}", False, "不存在")
    except Exception as exc:
        rep.add("读取", False, f"{type(exc).__name__}: {exc}")
    finally:
        robot.disconnect()
    return rep


def calibration_files(config_root: Path, cfg: dict[str, Any]) -> list[Path]:
    names = cfg.get("calibration_files") or []
    return [config_root / "calib" / str(n) for n in names]
