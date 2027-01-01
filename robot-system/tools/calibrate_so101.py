#!/usr/bin/env python3
"""SO-101 标定向导（ADR-0029）：把机器人配置里的 null 换成实测值，未完成时拒绝上电。

    PY=$EMB_TRAIN_PY            # 需要 lerobot ≥ 0.6（训练环境已装；主环境 uv sync --extra so101）
    $PY tools/calibrate_so101.py check  --robot wheeled_single_arm_real              # 只读：列出缺项，缺一项退出码 1
    $PY tools/calibrate_so101.py motors --robot wheeled_single_arm_real --arm arm    # LeRobot 舵机中位 / 行程（交互）
    $PY tools/calibrate_so101.py zero   --robot wheeled_single_arm_real --arm arm --write
    $PY tools/calibrate_so101.py limits --robot wheeled_single_arm_real --arm arm --seconds 60 --write
    $PY tools/calibrate_so101.py effort --robot wheeled_single_arm_real --arm arm --servo 12v --write
    $PY tools/calibrate_so101.py read   --robot wheeled_single_arm_real --arm arm          # 复核：卸力读当前关节角（URDF 弧度）

顺序：motors → zero → limits → effort → check。`zero` / `limits` 期间舵机**卸力**（手扶住手臂），不下发任何运动指令。
`--write` 写回 `configs/robot/<robot>.yaml`（只改对应键，保留注释）和该臂的安全配置 `configs/safety/<名>.json`；
每一步的原始读数写在 `configs/calib/_work/so101_<臂>_<步骤>.json`，作为标定记录提交。
算法与写回逻辑在 `emb_hal.so101_calibration`（有单元测试）；本脚本只做交互和设备读数。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np
import yaml

from emb_hal import so101_calibration as cal

CONFIGS = ROOT / "configs"
WORK = CONFIGS / "calib" / "_work"


def _set_root(root: Path) -> None:
    """`--config-root`：在配置副本上演练整个流程（测试 / 干跑），不碰仓库里的配置。"""
    global CONFIGS, WORK
    CONFIGS, WORK = root, root / "calib" / "_work"


def _robot_path(robot: str) -> Path:
    return CONFIGS / "robot" / f"{robot}.yaml"


def _load(robot: str) -> dict[str, Any]:
    return dict(yaml.safe_load(_robot_path(robot).read_text(encoding="utf-8")))


def _hw_limits(doc: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    """硬件描述的臂关节限位（5 个关节 + 夹爪）；机器人配置 `hardware:` 指定描述名，默认 wheeled_single_arm。"""
    from emb_core.hardware import HardwareSpec, default_spec_path

    p = default_spec_path(CONFIGS, str(doc.get("hardware", "wheeled_single_arm")))
    if not p.is_file():
        return None
    spec = HardwareSpec.load(p)
    g = spec.raw["arms"]["gripper"]["limit"]
    return [j.lower for j in spec.arm_joints] + [float(g[0])], [
        j.upper for j in spec.arm_joints
    ] + [float(g[1])]


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _save_work(arm: str, step: str, data: dict[str, Any]) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / f"so101_{arm}_{step}.json"
    data = {"date": dt.datetime.now().isoformat(timespec="seconds"), **data}
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def _write_robot(robot: str, arm: str, fields: dict[str, Any]) -> None:
    p = _robot_path(robot)
    p.write_text(cal.set_arm_fields(p.read_text(encoding="utf-8"), arm, fields), encoding="utf-8")
    print(f"已写回 {_rel(p)}：{', '.join(fields)}")


def _safety_path(doc: dict[str, Any], arm: str) -> Path | None:
    name = dict(doc.get("safety") or {}).get(arm)
    return None if not name else CONFIGS / "safety" / f"{name}.json"


def _open_arm(doc: dict[str, Any], arm: str, raw_only: bool = True) -> Any:
    """按机器人配置打开一条臂用于读数：限位用占位值（±π，只读不下发），零位标定要求关闭。连接后舵机卸力。"""
    from emb_hal.so101 import SO101Arm

    c = dict(doc["arms"][arm])
    kind = c.pop("type", None)
    if kind == "fake_so101":  # 干跑配置：假从臂（emb_hal.fakes），流程与真机相同
        from emb_hal.fakes import FakeSOFollower

        c["device_factory"] = lambda role, kw: FakeSOFollower(kw)
    c.update(lower_rad=[-np.pi] * 6, upper_rad=[np.pi] * 6, require_zero_calibration=False)
    if raw_only:
        c.update(joint_signs=None, joint_offsets_rad=None)
    for k in ("joint_signs", "joint_offsets_rad"):
        if c.get(k) is not None and any(v is None for v in c[k]):
            c[k] = None
    a = SO101Arm(name=arm, **c)
    a.connect()
    bus = getattr(a._device, "bus", None)
    if bus is not None:
        bus.disable_torque()
    return a


def _mean_raw(a: Any, seconds: float = 1.0) -> np.ndarray:
    xs, t0 = [], time.monotonic()
    while time.monotonic() - t0 < seconds:
        xs.append(a.read_raw())
        time.sleep(0.02)
    return np.mean(np.asarray(xs), axis=0)


# ---------------------------------------------------------------- 子命令


def cmd_check(a: argparse.Namespace) -> int:
    doc = _load(a.robot)
    hw = _hw_limits(doc)
    bad = 0
    for arm, c in dict(doc.get("arms") or {}).items():
        if str(c.get("type")) != "so101":
            continue
        sp = _safety_path(doc, arm)
        sdoc = json.loads(sp.read_text(encoding="utf-8")) if sp and sp.is_file() else None
        print(f"臂 {arm}（{c.get('port')}）：")
        for it in cal.calibration_status(arm, c, sdoc, hw, check_files=not a.no_files):
            bad += not it.ok
            print(
                f"  [{'通过' if it.ok else '缺'}] {it.name}：{it.detail}"
                + ("" if it.ok else f"\n        → {it.fix}")
            )
    print(
        "标定完整，可以进入上电分级验收（tools/bringup.py）"
        if not bad
        else f"有 {bad} 项未标定：不允许上电运动"
    )
    return 0 if not bad else 1


def cmd_motors(a: argparse.Namespace) -> int:
    from emb_hal.so101 import lerobot_device

    c = dict(_load(a.robot)["arms"][a.arm])
    kw = {"port": c["port"], "id": c.get("device_id") or a.arm, "use_degrees": True}
    if c.get("calibration_dir"):
        kw["calibration_dir"] = Path(str(c["calibration_dir"])).expanduser()
    dev = lerobot_device(str(c.get("role", "follower")), kw)
    print("LeRobot 舵机标定：按提示把手臂摆到行程中位、再逐个关节推满行程。")
    dev.connect(calibrate=False)
    try:
        dev.calibrate()
    finally:
        dev.disconnect()
    print(f"标定文件：{dev.calibration_fpath}")
    return 0


def cmd_zero(a: argparse.Namespace) -> int:
    doc = _load(a.robot)
    names = list(
        doc["arms"][a.arm].get("joint_names")
        or ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    )
    arm = _open_arm(doc, a.arm)
    try:
        input(
            "舵机已卸力。把手臂摆到 URDF 零位姿态（见 docs/guides/wheeled-single-arm-bringup.md §3），回车……"
        )
        v0 = _mean_raw(arm)
        moved = v0.copy()
        for i, n in enumerate(names[:5]):
            input(f"  只把 {n} 从零位朝 URDF 正方向转 20 ~ 40°（其余不动），回车……")
            moved[i] = _mean_raw(arm)[i]
            input(f"  把 {n} 转回零位，回车……")
    finally:
        arm.disconnect()
    signs = cal.signs_from_motion(v0[:5], moved[:5]) + [1.0]
    offsets = cal.offsets_from_zero(v0[:5], signs[:5]) + [0.0]
    print("joint_signs:", signs)
    print("joint_offsets_rad:", offsets)
    print("（符号 / 偏置）", cal.nominal_zero_note(signs, offsets))
    _save_work(
        a.arm,
        "zero",
        {
            "v_zero_deg": v0.tolist(),
            "v_moved_deg": moved.tolist(),
            "joint_signs": signs,
            "joint_offsets_rad": offsets,
        },
    )
    if a.write:
        _write_robot(a.robot, a.arm, {"joint_signs": signs, "joint_offsets_rad": offsets})
    return 0


def cmd_read(a: argparse.Namespace) -> int:
    """卸力读 1 s 平均的关节角：零位标定后摆回零位姿态复核（各关节 |q| < 0.05 rad）。"""
    doc = _load(a.robot)
    arm = _open_arm(doc, a.arm, raw_only=False)
    try:
        xs, t0 = [], time.monotonic()
        while time.monotonic() - t0 < 1.0:
            xs.append(np.asarray(arm.read_state().position_rad))
            time.sleep(0.02)
        raw = _mean_raw(arm, 0.2)
    finally:
        arm.disconnect()
    q = np.mean(np.asarray(xs), axis=0)
    for n, v, r in zip(arm.joint_names, q, raw, strict=True):
        print(f"{n:>14}: {v:+.3f} rad（{np.degrees(v):+6.1f}°）  LeRobot 读数 {r:+7.2f}")
    return 0


def cmd_limits(a: argparse.Namespace) -> int:
    doc = _load(a.robot)
    c = doc["arms"][a.arm]
    if not (cal._filled(c.get("joint_signs")) and cal._filled(c.get("joint_offsets_rad"))):
        print("先做零位标定（zero --write）：限位要按 URDF 弧度记录", file=sys.stderr)
        return 1
    arm = _open_arm(doc, a.arm, raw_only=False)
    print(
        f"舵机已卸力。{a.seconds:.0f} s 内逐个关节缓慢推到两端（夹爪全开、全闭各一次）……",
        flush=True,
    )
    samples, t0 = [], time.monotonic()
    try:
        while time.monotonic() - t0 < a.seconds:
            samples.append(np.asarray(arm.read_state().position_rad))
            time.sleep(0.02)
    finally:
        arm.disconnect()
    lo, hi = cal.limits_from_samples(np.asarray(samples), a.margin_rad)
    hw = _hw_limits(doc)
    if hw is not None:
        lo, hi, notes = cal.clamp_to_hardware(lo, hi, *hw)
        for n in notes:
            print("  ！", n)
    print("lower_rad:", lo)
    print("upper_rad:", hi)
    _save_work(
        a.arm,
        "limits",
        {"samples": len(samples), "margin_rad": a.margin_rad, "lower_rad": lo, "upper_rad": hi},
    )
    if a.write:
        _write_robot(a.robot, a.arm, {"lower_rad": lo, "upper_rad": hi})
        sp = _safety_path(doc, a.arm)
        if sp is not None:
            # 安全链限位再内缩 safety_margin_rad：越界先由安全链拦下，设备层裁剪只是最后一道
            m = a.safety_margin_rad
            cal.update_safety_json(
                sp, joint_limits=([round(v + m, 4) for v in lo], [round(v - m, 4) for v in hi])
            )
            print(f"已写回 {_rel(sp)}：joint_limits（再内缩 {m} rad）")
    return 0


def cmd_effort(a: argparse.Namespace) -> int:
    doc = _load(a.robot)
    nm = round(cal.SERVO_STALL_NM[a.servo], 3)
    lim = cal.effort_limits(nm, a.fraction)
    print(
        f"STS3215 {a.servo} 堵转扭矩（厂家标称）{nm} N·m → load_to_nm；安全链力矩上限 {lim[0]} N·m（× {a.fraction}）"
    )
    _save_work(
        a.arm,
        "effort",
        {
            "servo": a.servo,
            "load_to_nm": nm,
            "fraction": a.fraction,
            "source": "厂家标称值，未实测",
        },
    )
    if a.write:
        _write_robot(a.robot, a.arm, {"load_to_nm": nm})
        sp = _safety_path(doc, a.arm)
        if sp is not None:
            cal.update_safety_json(sp, max_abs_nm=lim)
            print(f"已写回 {_rel(sp)}：effort_limits.max_abs_nm")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("check", cmd_check),
        ("motors", cmd_motors),
        ("zero", cmd_zero),
        ("limits", cmd_limits),
        ("effort", cmd_effort),
        ("read", cmd_read),
    ):
        p = sub.add_parser(name)
        p.add_argument("--robot", default="wheeled_single_arm_real", help="configs/robot/<名>.yaml")
        p.add_argument(
            "--config-root", default=None, help="配置根目录（默认仓库 configs/；演练时指向副本）"
        )
        if name != "check":
            p.add_argument("--arm", default="arm")
        if name in ("zero", "limits", "effort"):
            p.add_argument("--write", action="store_true")
        p.set_defaults(func=fn)
        if name == "check":
            p.add_argument(
                "--no-files", action="store_true", help="不检查 LeRobot 标定文件（配置评审时用）"
            )
        if name == "limits":
            p.add_argument("--seconds", type=float, default=60.0)
            p.add_argument("--margin-rad", type=float, default=0.05)
            p.add_argument("--safety-margin-rad", type=float, default=0.05)
        if name == "effort":
            p.add_argument("--servo", choices=sorted(cal.SERVO_STALL_NM), required=True)
            p.add_argument("--fraction", type=float, default=0.6)
    a = ap.parse_args(argv)
    if a.config_root:
        _set_root(Path(a.config_root))
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
