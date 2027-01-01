#!/usr/bin/env python3
"""客餐厅 MuJoCo 场景演示：加载 → 各相机渲染存图 → 脚本专家抓取放置一次 → 打印结果。

    source tools/env.sh && $EMB_PY demos/demo_mujoco_living_room.py

需要 MuJoCo（`MUJOCO_GL=egl` 使用 NVIDIA 驱动离屏渲染；没有 GPU 时设为 osmesa）。
"""

from __future__ import annotations

import json
import os
import time

import _path
import numpy as np

from emb_apps.build import build_session
from emb_core.config import load_experiment
from emb_core.interfaces import SkillStatus
from emb_skills import ControlLoop

os.environ.setdefault("MUJOCO_GL", "egl")


def save_png(path: str, img: np.ndarray) -> None:
    """不依赖 Pillow 的最小 PNG 写入（zlib + 标准 PNG 块）。"""
    import struct
    import zlib

    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def main() -> int:
    cfg = load_experiment(
        "living_room_expert",
        config_root=_path.CONFIGS,
        overrides=["task.protocol.trials_per_condition=1"],
    )
    t0 = time.perf_counter()
    with build_session(cfg, _path.CONFIGS, with_policy=True, with_task=True) as s:
        s.robot.connect()
        print(f"加载场景 {time.perf_counter() - t0:.2f} s")
        scene = s.extras["scene"]
        obs = s.robot.read_observation()
        for name, frame in obs.images.items():
            p = _path.OUT / f"living_room_{name}.png"
            save_png(str(p), np.asarray(frame.color))
            print(f"相机 {name}: {frame.width}x{frame.height} → {p}")

        loop = ControlLoop(s.robot, s.policy, s.safety, s.clock, s.loop)  # type: ignore[arg-type]
        trial = s.protocol.trials()[0]  # type: ignore[union-attr]
        s.task.reset(s.robot, np.random.default_rng(0), trial.condition.params)  # type: ignore[union-attr]
        ts = s.clock.now_s()
        phases: list[tuple[float, str]] = []

        def step_hook(o, _):  # type: ignore[no-untyped-def]
            ph = getattr(s.policy, "phase", "")
            if not phases or phases[-1][1] != ph:
                phases.append((round(s.clock.now_s() - ts, 2), ph))
            return s.task.check(o, s.clock.now_s() - ts)  # type: ignore[union-attr]

        t1 = time.perf_counter()
        r = loop.run(obs_hook=s.task.augment, step_hook=step_hook)  # type: ignore[union-attr]
        wall = time.perf_counter() - t1
        print(
            f"结果：{r.status.value} / {r.reason}，仿真 {r.duration_s:.1f} s，墙钟 {wall:.1f} s（实时率 {r.duration_s / wall:.1f}x）"
        )
        print("阶段：", phases)
        cube = scene.object_pose("cube")[:3, 3]
        bowl = scene.object_pose("bowl")[:3, 3]
        print(
            f"方块 {np.round(cube, 3)}，碗 {np.round(bowl, 3)}，水平误差 {np.linalg.norm(cube[:2] - bowl[:2]) * 100:.1f} cm"
        )
        final = s.robot.read_observation()
        for name, frame in final.images.items():
            save_png(str(_path.OUT / f"living_room_{name}_after.png"), np.asarray(frame.color))
        (_path.OUT / "living_room_demo.json").write_text(
            json.dumps(
                {"status": r.status.value, "reason": r.reason, "phases": phases},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
    return 0 if r.status is SkillStatus.SUCCEEDED else 1


if __name__ == "__main__":
    raise SystemExit(main())
