"""SO-101 标定的纯算法与配置读写（ADR-0029）：零位 / 符号、关节限位、力矩换算、标定完整性检查。

不导入 lerobot、不连接设备，`tools/calibrate_so101.py`（向导）与 `tools/preflight.py`（上机检查）共用，有单元测试。

坐标约定（与 `emb_hal.so101` 一致）：`q_urdf = sign × deg2rad(v_lerobot) + offset`。
- 零位：手臂摆到 URDF 零位姿态（docs/guides/wheeled-single-arm-bringup.md 附图说明）时读到 `v0`，
  则 `offset = −sign × deg2rad(v0)`；
- 符号：从零位把每个关节朝 URDF 正方向（右手定则绕关节轴）转 ≥ 15°，读数增大则 sign = +1，减小则 −1。
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# STS3215 堵转扭矩（厂家标称值，非实测）：Present_Load 的 ±1000 对应这个力矩
SERVO_STALL_NM = {"12v": 30.0 * 0.0980665, "7v4": 19.5 * 0.0980665}
MIN_MOTION_DEG = 15.0  # 符号判定要求的最小转动量（读数噪声约 0.1°）


def lerobot_calibration_path(
    device_id: str, role: str = "follower", calibration_dir: str | None = None
) -> Path:
    """LeRobot 0.6 的标定文件位置（与 `lerobot.utils.constants` 同一规则）。"""
    if calibration_dir:
        return Path(calibration_dir).expanduser() / f"{device_id}.json"
    hf_home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
    home = Path(os.getenv("HF_LEROBOT_HOME", str(hf_home / "lerobot"))).expanduser()
    cal = Path(os.getenv("HF_LEROBOT_CALIBRATION", str(home / "calibration"))).expanduser()
    sub = ("robots", "so_follower") if role == "follower" else ("teleoperators", "so_leader")
    return cal.joinpath(*sub) / f"{device_id}.json"


# ---------------------------------------------------------------- 零位与符号


def signs_from_motion(
    v_zero_deg: Sequence[float],
    v_moved_deg: Sequence[float],
    min_motion_deg: float = MIN_MOTION_DEG,
) -> list[float]:
    """每个关节单独朝 URDF 正方向转动后的读数 → 符号。转动量不足时报错（没转或转错关节）。"""
    z, m = np.asarray(v_zero_deg, float), np.asarray(v_moved_deg, float)
    d = m - z
    small = [i for i, v in enumerate(d) if abs(v) < min_motion_deg]
    if small:
        raise ValueError(
            f"关节 {small} 转动不足 {min_motion_deg}°（实际 {np.round(d[small], 1).tolist()}）"
        )
    return [1.0 if v > 0 else -1.0 for v in d]


def offsets_from_zero(v_zero_deg: Sequence[float], signs: Sequence[float]) -> list[float]:
    """URDF 零位姿态下的读数 → 偏置（弧度），使该姿态换算为 0。"""
    z, s = np.asarray(v_zero_deg, float), np.asarray(signs, float)
    return [round(float(v), 5) for v in -s * np.deg2rad(z)]


def limits_from_samples(samples: np.ndarray, margin_rad: float) -> tuple[list[float], list[float]]:
    """手动推到两端记录的关节角（URDF 弧度）→ 内缩 margin 的软限位。"""
    s = np.asarray(samples, float)
    lo, hi = s.min(0) + margin_rad, s.max(0) - margin_rad
    if np.any(lo >= hi):
        bad = [i for i in range(len(lo)) if lo[i] >= hi[i]]
        raise ValueError(f"关节 {bad} 活动范围小于 2 × margin，检查是否漏推了这些关节")
    return [round(float(v), 4) for v in lo], [round(float(v), 4) for v in hi]


def clamp_to_hardware(
    lo: Sequence[float], hi: Sequence[float], hw_lo: Sequence[float], hw_hi: Sequence[float]
) -> tuple[list[float], list[float], list[str]]:
    """实测限位与硬件描述限位取交集；超出的关节返回说明（实测比设计宽通常是零位标错了）。"""
    out_lo, out_hi, notes = [], [], []
    for i, (a, b, c, d) in enumerate(zip(lo, hi, hw_lo, hw_hi, strict=True)):
        if a < c - 1e-9 or b > d + 1e-9:
            notes.append(
                f"关节 {i} 实测 [{a:.2f}, {b:.2f}] 超出硬件描述 [{c:.2f}, {d:.2f}]，按硬件描述收紧"
            )
        out_lo.append(round(max(a, c), 4))
        out_hi.append(round(min(b, d), 4))
    return out_lo, out_hi, notes


def effort_limits(load_to_nm: float, fraction: float = 0.6, n: int = 6) -> list[float]:
    """安全链力矩上限：额定力矩的 `fraction`（首次上机 0.6，碰撞时先于舵机过载保护触发）。"""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction 应在 (0, 1]")
    return [round(load_to_nm * fraction, 3)] * n


# ---------------------------------------------------------------- 配置写回（保留注释）


def _fmt(v: Any) -> str:
    if isinstance(v, list | tuple):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, float):
        return repr(round(v, 6))
    return str(v)


def set_arm_fields(text: str, arm: str, fields: Mapping[str, Any]) -> str:
    """在机器人配置 YAML 文本里改 `arms.<arm>.<键>` 的值，保留注释与其他内容；键不存在时插在该臂第一行之后。"""
    lines = text.splitlines(keepends=True)
    try:
        a0 = next(i for i, ln in enumerate(lines) if ln.rstrip() == "arms:")
        h = next(
            i
            for i in range(a0 + 1, len(lines))
            if re.match(rf"^  {re.escape(arm)}:\s*(#.*)?$", lines[i])
        )
    except StopIteration as exc:
        raise KeyError(f"配置里没有 arms.{arm}") from exc
    end = next(
        (
            i
            for i in range(h + 1, len(lines))
            if lines[i].strip() and len(lines[i]) - len(lines[i].lstrip()) <= 2
        ),
        len(lines),
    )
    for key, value in fields.items():
        pat = re.compile(rf"^(    {re.escape(key)}:\s*)(.*?)(\s+#.*)?$")
        for i in range(h + 1, end):
            m = pat.match(lines[i].rstrip("\n"))
            if m:
                comment = m.group(3) or ""
                lines[i] = f"{m.group(1)}{_fmt(value)}{comment}\n"
                break
        else:
            lines.insert(h + 1, f"    {key}: {_fmt(value)}\n")
            end += 1
    return "".join(lines)


def update_safety_json(
    path: Path,
    joint_limits: tuple[list[float], list[float]] | None = None,
    max_abs_nm: list[float] | None = None,
) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    if joint_limits is not None:
        d["joint_limits"]["lower_rad"], d["joint_limits"]["upper_rad"] = joint_limits
    if max_abs_nm is not None:
        d["effort_limits"]["max_abs_nm"] = max_abs_nm
    path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 完整性检查


@dataclass(frozen=True)
class CalItem:
    name: str
    ok: bool
    detail: str
    fix: str = ""


def _filled(v: Any, n: int = 6) -> bool:
    return isinstance(v, list | tuple) and len(v) == n and all(x is not None for x in v)


def calibration_status(
    arm: str,
    arm_cfg: Mapping[str, Any],
    safety_doc: Mapping[str, Any] | None,
    hw_limits: tuple[Sequence[float], Sequence[float]] | None = None,
    check_files: bool = True,
) -> list[CalItem]:
    """一条 SO-101 的标定是否完整。任何一项不通过 = 不允许上电运动（tools/calibrate_so101.py check 退出码 1）。"""
    items: list[CalItem] = []
    tool = "tools/calibrate_so101.py"
    dev = str(arm_cfg.get("device_id") or arm)
    if check_files:
        p = lerobot_calibration_path(
            dev, str(arm_cfg.get("role", "follower")), arm_cfg.get("calibration_dir")
        )
        items.append(
            CalItem("舵机标定（LeRobot）", p.is_file(), str(p), f"{tool} motors --arm {arm}")
        )
    zero = _filled(arm_cfg.get("joint_signs")) and _filled(arm_cfg.get("joint_offsets_rad"))
    items.append(
        CalItem(
            "零位 / 符号",
            zero,
            "joint_signs / joint_offsets_rad" + ("" if zero else " 为空"),
            f"{tool} zero --arm {arm} --write",
        )
    )
    lim = _filled(arm_cfg.get("lower_rad")) and _filled(arm_cfg.get("upper_rad"))
    detail = "lower_rad / upper_rad"
    if lim:
        lo, hi = list(arm_cfg["lower_rad"]), list(arm_cfg["upper_rad"])
        narrow = [i for i in range(5) if hi[i] - lo[i] < 0.5]
        if narrow:
            lim, detail = False, f"关节 {narrow} 范围 < 0.5 rad（漏推了？）"
        elif hw_limits is not None:
            out = [
                i
                for i in range(5)
                if lo[i] < hw_limits[0][i] - 1e-6 or hi[i] > hw_limits[1][i] + 1e-6
            ]
            if out:
                lim, detail = False, f"关节 {out} 超出硬件描述限位"
    else:
        detail += " 为空"
    items.append(
        CalItem("关节限位（机器人配置）", lim, detail, f"{tool} limits --arm {arm} --write")
    )
    load = arm_cfg.get("load_to_nm") is not None
    items.append(
        CalItem(
            "力矩换算",
            load,
            f"load_to_nm = {arm_cfg.get('load_to_nm')}",
            f"{tool} effort --arm {arm} --servo 12v --write",
        )
    )
    if safety_doc is not None:
        jl = dict(safety_doc.get("joint_limits") or {})
        s_ok = _filled(jl.get("lower_rad")) and _filled(jl.get("upper_rad"))
        if s_ok and lim:
            s_ok = all(
                jl["lower_rad"][i] >= arm_cfg["lower_rad"][i] - 1e-6
                and jl["upper_rad"][i] <= arm_cfg["upper_rad"][i] + 1e-6
                for i in range(6)
            )
        items.append(
            CalItem(
                "安全链限位",
                s_ok,
                "joint_limits 已填写且不宽于设备限位"
                if s_ok
                else "joint_limits 为空或宽于设备限位",
                f"{tool} limits --arm {arm} --write",
            )
        )
        el = dict(safety_doc.get("effort_limits") or {})
        e_ok = _filled(el.get("max_abs_nm")) or not el.get("require_effort", False)
        items.append(
            CalItem(
                "安全链力矩上限",
                e_ok,
                f"max_abs_nm = {el.get('max_abs_nm')}",
                f"{tool} effort --arm {arm} --write",
            )
        )
    return items


def nominal_zero_note(signs: Sequence[float], offsets: Sequence[float]) -> str:
    """零位标定结果的人读摘要（写进标定记录）。"""
    return "，".join(
        f"{s:+.0f}/{math.degrees(o):+.1f}°" for s, o in zip(signs, offsets, strict=True)
    )
