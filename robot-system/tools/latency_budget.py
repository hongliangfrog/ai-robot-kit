#!/usr/bin/env python3
"""轮式单臂端到端时延预算（ADR-0029）：开发机上**实测**上位机计算部分，**按协议计算**总线传输部分，真机才能测的列为待测。

    $EMB_PY tools/latency_budget.py --out docs/report/single-arm-latency-budget.md

实测（本机，假设备 / 合成数据，单线程）：
- SO-101 适配器一次读 + 写（单位换算、限位裁剪、遥测解析；假从臂，不含总线）；
- 底盘协议：CMD_VEL 编码、ODOM 解帧 + CRC；
- 头部 RGB-D 像素检测（640×480 合成帧，客餐厅物体原型库）；
- SO-101 逆运动学（DLS，so101_arm 链，随机可达目标）。
计算（数据手册 / 协议常数）：Feetech 总线 1 Mbps 同步读写 6 个舵机、底盘串口 115200 bps 的帧长。
待测：USB 串口转换芯片缓冲延迟、RealSense 曝光到出帧、舵机响应时间、底盘电机响应——见报告"真机待测"一节的测量方法。
"""

from __future__ import annotations

import argparse
import statistics
import struct
import sys
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

import numpy as np


def bench(fn: Callable[[], object], n: int, warmup: int = 20) -> tuple[float, float]:
    """返回（中位数, p95），毫秒。"""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]


def feetech_sync_ms(n_motors: int, data_len: int, baud: int = 1_000_000) -> float:
    """Feetech 协议 1：SYNC READ 指令包 + n 个状态包的线上时间（10 bit/字节，不含舵机返回延迟）。"""
    instr = 4 + 1 + 1 + 2 + n_motors + 1  # FF FF ID LEN INST ADDR LEN ids… CHK
    status = n_motors * (4 + 1 + data_len + 1)  # FF FF ID LEN ERR data… CHK
    return (instr + status) * 10 / baud * 1e3


def feetech_sync_write_ms(n_motors: int, data_len: int, baud: int = 1_000_000) -> float:
    return (4 + 1 + 2 + n_motors * (1 + data_len) + 1) * 10 / baud * 1e3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("-n", type=int, default=300)
    a = ap.parse_args(argv)
    rows: list[tuple[str, str, str, str]] = []  # 环节, 中位数, p95, 来源

    # 1) SO-101 适配器（假从臂）
    from emb_core.types import JointCommand
    from emb_hal.fakes import FakeSOFollower
    from emb_hal.so101 import SO101Arm

    arm = SO101Arm(
        port="/dev/null",
        lower_rad=[-2] * 6,
        upper_rad=[2] * 6,
        load_to_nm=2.94,
        device_factory=lambda role, kw: FakeSOFollower(kw),
    )
    arm.connect()
    cmd = JointCommand(position_rad=np.array([0.1, -0.2, 0.3, 0.1, 0.0, 0.5]))
    m, p = bench(lambda: (arm.read_state(), arm.send_command(cmd)), a.n)
    rows.append(("SO-101 适配器读 + 写（不含总线）", f"{m:.3f}", f"{p:.3f}", "实测"))

    # 2) 底盘协议
    from emb_hal.real_base import CMD_VEL, ODOM, FrameParser, encode_frame

    odom = encode_frame(ODOM, struct.pack("<6fI", 1, 2, 0.5, 0.1, 0, 0.2, 1234))
    parser = FrameParser()

    def proto() -> None:
        encode_frame(CMD_VEL, struct.pack("<3fH", 0.2, 0.0, 0.1, 7))
        parser.feed(odom)

    m, p = bench(proto, a.n * 10)
    rows.append(("底盘协议：CMD_VEL 编码 + ODOM 解帧", f"{m:.4f}", f"{p:.4f}", "实测"))

    # 3) RGB-D 像素检测（640×480）
    from emb_core.config import load_yaml
    from emb_core.geometry import Transform
    from emb_core.types import CameraFrame, CameraIntrinsics
    from emb_mapping.rgbd_detector import ObjectCatalog, RgbdObjectDetector

    cat = ObjectCatalog.from_dict(
        load_yaml(ROOT / "configs" / "perception" / "living_room_objects.yaml")
    )
    det = RgbdObjectDetector(cat, lambda: Transform.identity())
    rng = np.random.default_rng(0)
    color = (90 + rng.integers(0, 40, (480, 640, 3))).astype(np.uint8)
    color[200:240, 300:340] = (200, 40, 40)  # 一个红色方块
    depth = np.full((480, 640), 1.2, np.float32)
    depth[200:240, 300:340] = 1.0
    frame = CameraFrame(color, 0.0, "head", depth, CameraIntrinsics(640, 480, 600, 600, 320, 240))
    m, p = bench(lambda: det.detect(frame), max(30, a.n // 10), warmup=3)
    rows.append(("头部 RGB-D 像素检测（640×480）", f"{m:.1f}", f"{p:.1f}", "实测"))
    from emb_mapping.rgbd_detector import downsample_frame

    small = downsample_frame(frame, 320)
    m, p = bench(lambda: det.detect(small), max(30, a.n // 10), warmup=3)
    rows.append(
        ("头部 RGB-D 像素检测（降采样到 320×240，真机配置默认）", f"{m:.1f}", f"{p:.1f}", "实测")
    )

    # 4) 逆运动学
    from emb_core.ik_dls import solve
    from emb_core.kinematics import KinematicChain

    chain = KinematicChain.from_yaml(ROOT / "configs" / "robot" / "chains" / "so101_arm.yaml")
    lo, hi = np.array([-1.9, -1.7, -1.5, -1.7, -2.7]), np.array([1.9, 1.7, 1.5, 1.7, 2.7])
    targets = [chain.forward(rng.uniform(lo * 0.6, hi * 0.6)) for _ in range(50)]
    k = iter(range(10**9))
    m, p = bench(
        lambda: solve(chain, targets[next(k) % 50], np.zeros(5), lo, hi),
        max(50, a.n // 3),
        warmup=5,
    )
    rows.append(("SO-101 逆运动学（DLS，5 关节）", f"{m:.2f}", f"{p:.2f}", "实测"))
    arm.disconnect()

    # 5) 线上传输时间（计算）
    rd = feetech_sync_ms(6, 2)
    wr = feetech_sync_write_ms(6, 2)
    tele = 4 * feetech_sync_ms(6, 2) + feetech_sync_ms(6, 1)
    rows += [
        (
            "Feetech 同步读 Present_Position（6 舵机，1 Mbps）",
            f"{rd:.2f}",
            "-",
            "计算（不含舵机返回延迟）",
        ),
        ("Feetech 同步写 Goal_Position（6 舵机）", f"{wr:.2f}", "-", "计算（同步写无应答）"),
        (
            "每周期附加遥测（Load；温度 / 电压 / 电流 / Status 1 Hz 即可）",
            f"{feetech_sync_ms(6, 2):.2f}",
            "-",
            f"计算（全部遥测每次 {tele:.2f} ms）",
        ),
        ("底盘 CMD_VEL 帧（20 B，115200 bps）", f"{20 * 10 / 115200 * 1e3:.2f}", "-", "计算"),
        (
            "底盘 ODOM 帧（34 B）+ 下位机 50 Hz 上报间隔",
            f"{34 * 10 / 115200 * 1e3:.2f} + ≤20",
            "-",
            "计算 + 固件常数",
        ),
        ("RealSense 30 fps 帧间隔", "≤33.3", "-", "配置常数"),
    ]

    lines = [
        "# 轮式单臂端到端时延预算",
        "",
        f"由 `tools/latency_budget.py` 生成（{time.strftime('%Y-%m-%d')}，开发机单线程，测量时 1 分钟负载 "
        f"{__import__('os').getloadavg()[0]:.1f}；实测项为本机数值，到上车电脑要重测）。",
        "",
        "逆运动学 p95 远大于中位数：目标在边界附近时 DLS 会换种子重启（最多 12 次）。技能层每次抓取只解几次，不在 30 Hz 回路里。",
        "",
        "| 环节 | 中位数 (ms) | p95 (ms) | 来源 |",
        "|---|---|---|---|",
        *(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rows),
        "",
        "## 控制回路（30 Hz，周期 33.3 ms）",
        "",
        f"手臂一个周期的总线时间约 {rd + wr + feetech_sync_ms(6, 2):.1f} ms（读位置 + 读负载 + 写目标）加上适配器计算，"
        "远小于 33 ms；瓶颈在 USB 串口转换芯片的缓冲延迟（见下）。",
        "",
        "## 感知到动作",
        "",
        "物体检测只在停靠后、抓取前做（不在 30 Hz 回路里）：帧间隔 + 检测 + 逆运动学之和决定抓取前的等待，"
        "不影响控制回路稳定性。",
        "",
        "## 真机待测（硬件到货后第一天）",
        "",
        "| 项 | 为什么要测 | 方法 |",
        "|---|---|---|",
        "| USB 串口转换芯片延迟 | FTDI 默认 latency_timer 16 ms，会让每次总线往返多 16 ms；CH343 / CH9102 不同 | "
        "`cat /sys/bus/usb-serial/devices/ttyUSB*/latency_timer`，FTDI 改为 1；`--log-level DEBUG` 看 LeRobot 的 read state 用时 |",
        "| 舵机返回延迟 | STS3215 Return_Delay_Time 寄存器，出厂值决定状态包间隔 | 读寄存器；同步读 6 舵机实测用时与上表计算值对比 |",
        "| RealSense 曝光到出帧 | 自动曝光在暗处拉长曝光 | 对着显示毫秒计时器的屏幕拍，比较画面时间与帧时间戳 |",
        "| 底盘指令到动 | 下位机加速度限幅 1 m/s² 之外的电机响应 | 下发阶跃速度，记录 ODOM 速度上升到 90% 的时间 |",
        "| 手臂指令到位 | 安全链限速 + 舵机 P 增益 16（LeRobot 默认）| `tools/bringup.py` L2 的跟踪误差；阶跃 0.1 rad 记录到位时间 |",
        "",
    ]
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
