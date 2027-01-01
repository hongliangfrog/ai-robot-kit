"""飞行记录器（路线图 A4）：每次失败自动保存"当时机器人看到了什么、记得什么、打算怎么做"，可离线重放。

顶级机器人团队的核心习惯：**每个失败都要能复现**。真机上失败往往一闪而过，事后只剩一句 `grasp_missed`，
没法判断是感知错、落地错还是执行错。飞行记录器在失败时写一个目录：

    <root>/<时间>_<任务 id>_<原因>/
        record.json      指令、意图、计划、执行步骤、失败原因、错误码、日志尾部、位姿、世界模型快照、配置摘要
        frames.npz       最近 N 帧头部相机（彩色 uint8、深度 float32、内参、相机位姿 4×4、时间戳）

- 帧缓冲是环形的（默认 6 帧），感知每读一帧就压入，**正常运行不写盘**；只有失败时落盘（开销极小）；
- 目录上限（默认 200 个），超出删最旧的；
- `load(path)` 读回为 `FlightRecord`，`tools/replay_failure.py` 用它离线重跑感知 → 落地 → 编译，
  对比当时的决策：改了代码后能立刻知道"这次还会不会错"。

隐私：只存头部相机最近几帧，保存在本机 `$EMB_DATA_DIR/flight_records/`，不上传；可在配置中关闭。
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.log import get_logger

_log = get_logger(__name__)


@dataclass
class Frame:
    stamp_s: float
    color: np.ndarray
    depth: np.ndarray | None
    intrinsics: tuple[float, float, float, float] | None  # fx, fy, cx, cy
    T_world_cam: np.ndarray


@dataclass
class FlightRecord:
    path: Path
    meta: dict[str, Any]
    frames: list[Frame] = field(default_factory=list)

    @property
    def reason(self) -> str:
        return str(self.meta.get("reason", ""))


class FlightRecorder:
    def __init__(
        self, root: str | Path, max_frames: int = 6, max_records: int = 200, enabled: bool = True
    ) -> None:
        self.root = Path(root)
        self.frames: deque[Frame] = deque(maxlen=max(1, int(max_frames)))
        self.max_records = int(max_records)
        self.enabled = bool(enabled)

    # ------------------------------------------------------------ 采集

    def push(self, frame: Any, T_world_cam: Any, stamp_s: float) -> None:
        """压入一帧（`CameraFrame` + 相机位姿）。只存引用的拷贝，不写盘。"""
        if not self.enabled:
            return
        K = getattr(frame, "intrinsics", None)
        if hasattr(T_world_cam, "rotation"):
            T = np.eye(4)
            T[:3, :3] = np.asarray(T_world_cam.rotation, dtype=np.float64)
            T[:3, 3] = np.asarray(T_world_cam.translation_m, dtype=np.float64)
        else:
            T = np.asarray(T_world_cam, dtype=np.float64).reshape(4, 4)
        depth = getattr(frame, "depth_m", None)
        self.frames.append(
            Frame(
                float(stamp_s),
                np.array(frame.color, dtype=np.uint8, copy=True),
                None if depth is None else np.array(depth, dtype=np.float32, copy=True),
                None if K is None else (float(K.fx), float(K.fy), float(K.cx), float(K.cy)),
                T.copy(),
            )
        )

    # ------------------------------------------------------------ 落盘

    def record(self, reason: str, meta: Mapping[str, Any]) -> Path | None:
        """失败时调用：写记录目录，返回路径。任何异常都只记日志（记录器不能让任务再失败一次）。"""
        if not self.enabled:
            return None
        try:
            slug = re.sub(r"[^0-9A-Za-z_-]+", "_", reason)[:40].strip("_") or "failure"
            tid = re.sub(r"[^0-9A-Za-z]+", "", str(meta.get("task_id", "")))[:12]
            name = f"{time.strftime('%Y%m%d_%H%M%S')}_{tid or 'na'}_{slug}"
            d = self.root / name
            i = 1
            while d.exists():
                d = self.root / f"{name}_{i}"
                i += 1
            d.mkdir(parents=True)
            body = dict(meta)
            body["reason"] = reason
            body["frames"] = len(self.frames)
            (d / "record.json").write_text(
                json.dumps(body, ensure_ascii=False, indent=2, default=_json_default),
                encoding="utf-8",
            )
            if self.frames:
                fr = list(self.frames)
                np.savez_compressed(
                    d / "frames.npz",
                    stamp_s=np.array([f.stamp_s for f in fr]),
                    color=np.stack([f.color for f in fr]),
                    depth=np.stack(
                        [
                            f.depth
                            if f.depth is not None
                            else np.full(f.color.shape[:2], np.nan, np.float32)
                            for f in fr
                        ]
                    ),
                    intrinsics=np.array([f.intrinsics or (np.nan,) * 4 for f in fr]),
                    T_world_cam=np.stack([f.T_world_cam for f in fr]),
                )
            self._prune()
            _log.info("飞行记录已保存", extra={"fields": {"path": str(d), "reason": reason}})
            return d
        except Exception:
            _log.exception("飞行记录保存失败")
            return None

    def _prune(self) -> None:
        dirs = sorted((p for p in self.root.iterdir() if p.is_dir()), key=lambda p: p.name)
        for p in dirs[: max(0, len(dirs) - self.max_records)]:
            shutil.rmtree(p, ignore_errors=True)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_")}
    return str(o)


def load(path: str | Path) -> FlightRecord:
    d = Path(path)
    meta = json.loads((d / "record.json").read_text(encoding="utf-8"))
    frames: list[Frame] = []
    npz = d / "frames.npz"
    if npz.is_file():
        z = np.load(npz)
        for i in range(z["color"].shape[0]):
            k = z["intrinsics"][i]
            depth = z["depth"][i]
            frames.append(
                Frame(
                    float(z["stamp_s"][i]),
                    z["color"][i],
                    None if np.all(np.isnan(depth)) else depth,
                    None
                    if np.any(np.isnan(k))
                    else (float(k[0]), float(k[1]), float(k[2]), float(k[3])),
                    z["T_world_cam"][i],
                )
            )
    return FlightRecord(d, meta, frames)


def list_records(root: str | Path) -> list[Path]:
    r = Path(root)
    if not r.is_dir():
        return []
    return sorted((p for p in r.iterdir() if (p / "record.json").is_file()), key=lambda p: p.name)


def to_camera_frame(f: Frame) -> Any:
    """记录帧 → `CameraFrame`（重放感知用）。"""
    from emb_core.types import CameraFrame, CameraIntrinsics

    K = None
    if f.intrinsics is not None:
        h, w = f.color.shape[:2]
        K = CameraIntrinsics(
            width=w,
            height=h,
            fx=f.intrinsics[0],
            fy=f.intrinsics[1],
            cx=f.intrinsics[2],
            cy=f.intrinsics[3],
        )
    return CameraFrame(color=f.color, stamp_s=f.stamp_s, depth_m=f.depth, intrinsics=K)


def summarize(records: Sequence[FlightRecord]) -> list[tuple[str, int]]:
    """按错误码聚类计数（"每周修前三类失败"用）。"""
    counts: dict[str, int] = {}
    for r in records:
        code = str((r.meta.get("explanation") or {}).get("code") or r.reason.split(":", 1)[0])
        counts[code] = counts.get(code, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])
