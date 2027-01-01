#!/usr/bin/env python3
"""录制学习策略的闭环演示视频（learning-deploy-plan E2）：头部相机 + 腕部相机并排，每帧标注策略、条件、结果。

    $EMB_TRAIN_PY tools/record_act_demo.py --out outputs/demo/act_demo.mp4 \\
        --clip living_room_act:train_region:2 --clip living_room_act:ood_far:1 \\
        --clip "living_room_act_onnx:train_region:1:policy.impl=cpp,policy.model_path=$M/act_int8_static_minmax.onnx"

`--clip 实验:条件:回合数[:覆盖1,覆盖2]` 可重复；所有片段拼成一个 mp4（30 fps，448×248）。
帧来自机器人自己的相机（策略看到的就是这些画面），不是额外的上帝视角。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(src))

import numpy as np

LABELS = {
    "living_room_act": "ACT (PyTorch)",
    "living_room_act_onnx": "ACT (ONNX)",
    "living_room_expert_v2": "scripted expert",
}


def _label(exp: str, overrides: list[str]) -> str:
    s = LABELS.get(exp, exp)
    for o in overrides:
        if o.startswith("policy.impl="):
            s += f" {o.split('=', 1)[1]}"
        if o.startswith("policy.model_path="):
            s += " " + Path(o.split("=", 1)[1]).stem.removeprefix("act_")
    return s


def _frame(obs: Any, text: str, status: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    head = np.asarray(obs.images["head"].color, np.uint8)
    wrist = np.asarray(obs.images["wrist"].color, np.uint8)
    canvas = np.zeros((head.shape[0] + 24, head.shape[1] + wrist.shape[1], 3), np.uint8)
    canvas[24:, : head.shape[1]] = head
    canvas[24:, head.shape[1] :] = wrist
    img = Image.fromarray(canvas)
    d = ImageDraw.Draw(img)
    d.text((4, 5), text, fill=(255, 255, 255))
    color = {"succeeded": (80, 220, 80), "failed": (240, 80, 80)}.get(status, (200, 200, 200))
    d.text((canvas.shape[1] - 90, 5), status or "running", fill=color)
    return np.asarray(img)


def run_clip(exp: str, cond: str, n: int, overrides: list[str], writer: Any) -> list[str]:
    from emb_apps.build import build_session
    from emb_core.config import load_experiment
    from emb_eval.runner import EvalRunner

    root = ROOT / "configs"
    cfg = load_experiment(exp, config_root=root, overrides=overrides)
    results = []
    with build_session(cfg, root, with_policy=True, with_task=True) as s:
        runner = EvalRunner(
            s.robot, s.policy, s.safety, s.task, s.clock, s.loop, s.protocol, auto_reset_safety=True
        )
        s.robot.connect()
        trials = [t for t in s.protocol.trials() if t.condition.name == cond][:n]  # type: ignore[union-attr]
        for k, trial in enumerate(trials):
            frames: list[Any] = []
            text = f"{_label(exp, overrides)} | {cond} #{k + 1}"

            def factory(_t: Any, buf: list[Any] = frames) -> Any:
                def record(obs: Any, _sent: Any) -> None:
                    buf.append(obs)

                return record

            r = runner.run_trial(trial, record_factory=factory)
            for o in frames:
                writer.write(_frame(o, text, ""))
            last = _frame(frames[-1], text, r.status) if frames else None
            for _ in range(30 if last is not None else 0):  # 结果停留 1 秒
                writer.write(last)
            results.append(f"{text}: {r.status} ({r.reason}), {len(frames)} 帧")
            print(results[-1], flush=True)
    return results


class _Writer:
    def __init__(self, path: Path, fps: int = 30) -> None:
        import av

        path.parent.mkdir(parents=True, exist_ok=True)
        self.c = av.open(str(path), "w")
        self.s = self.c.add_stream("libx264", rate=fps)
        self.s.pix_fmt = "yuv420p"
        self.s.options = {"crf": "23"}
        self._init = False

    def write(self, rgb: np.ndarray) -> None:
        import av

        if not self._init:
            self.s.height, self.s.width = (
                rgb.shape[0] - rgb.shape[0] % 2,
                rgb.shape[1] - rgb.shape[1] % 2,
            )
            self._init = True
        rgb = rgb[: self.s.height, : self.s.width]
        for p in self.s.encode(
            av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        ):
            self.c.mux(p)

    def close(self) -> None:
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", action="append", required=True)
    a = ap.parse_args(argv)
    w = _Writer(Path(a.out))
    lines: list[str] = []
    try:
        for c in a.clip:
            parts = c.split(":", 3)
            exp, cond, n = parts[0], parts[1], int(parts[2])
            ov = [x for x in (parts[3].split(",") if len(parts) > 3 else []) if x]
            lines += run_clip(exp, cond, n, ov, w)
    finally:
        w.close()
    Path(a.out).with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
