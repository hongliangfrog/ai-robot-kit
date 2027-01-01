"""运行时录制为 MCAP（方案 8.0.9：Foxglove 查看、失败回放）。

**状态：未验证（需要 `mcap` 包：`uv sync --extra mcap`）。**

作为控制循环的 `record_hook` 使用，每个周期写：
- `/joints/<臂>`：关节状态（JSON：names、position_rad、velocity_rad_s、effort_nm）
- `/command/<臂>`：经过安全链后下发的指令（JSON：position_rad、hold）
- `/features`：任务附加特征
- `/camera/<相机>`：JPEG 压缩图像（`foxglove.CompressedImage` 的 JSON 形式；需要 Pillow，缺失时跳过图像）

时间戳：MCAP 的 log_time 用单调时钟纳秒（`stamp_s * 1e9`），与本项目的时间约定一致。
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.errors import ConfigError
from emb_core.types import JointCommand, Observation

try:
    from mcap.writer import Writer
except ImportError as exc:
    raise ImportError("需要安装 mcap：uv sync --extra mcap") from exc


def _jpeg(img: np.ndarray, quality: int) -> bytes | None:
    try:
        from PIL import Image
    except ImportError:
        return None
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class McapRecorder:
    """把控制循环的数据写成 MCAP。用 `with` 保证文件正确收尾。"""

    def __init__(self, path: str | Path, images: bool = True, jpeg_quality: int = 80) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("wb")
        self._w = Writer(self._f)
        self._w.start(profile="", library="emb")
        self._schema = self._w.register_schema(name="emb.Json", encoding="jsonschema", data=b"{}")
        self._channels: dict[str, int] = {}
        self._images = bool(images)
        self._quality = int(jpeg_quality)
        self._seq = 0

    def _channel(self, topic: str) -> int:
        if topic not in self._channels:
            self._channels[topic] = self._w.register_channel(
                topic=topic, message_encoding="json", schema_id=self._schema
            )
        return self._channels[topic]

    def _write(self, topic: str, stamp_s: float, payload: Mapping[str, Any]) -> None:
        t = int(stamp_s * 1e9)
        self._w.add_message(
            channel_id=self._channel(topic),
            log_time=t,
            publish_time=t,
            sequence=self._seq,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )
        self._seq += 1

    def record(self, obs: Observation, commands: Mapping[str, JointCommand]) -> None:
        t = obs.stamp_s
        for arm, js in obs.joints.items():
            self._write(
                f"/joints/{arm}",
                t,
                {
                    "names": list(js.names),
                    "position_rad": js.position_rad.tolist(),
                    "velocity_rad_s": None
                    if js.velocity_rad_s is None
                    else js.velocity_rad_s.tolist(),
                    "effort_nm": None if js.effort_nm is None else js.effort_nm.tolist(),
                },
            )
        for arm, cmd in commands.items():
            self._write(
                f"/command/{arm}", t, {"position_rad": cmd.position_rad.tolist(), "hold": cmd.hold}
            )
        if obs.features:
            self._write(
                "/features", t, {k: np.asarray(v).tolist() for k, v in obs.features.items()}
            )
        if self._images:
            for cam, frame in obs.images.items():
                data = _jpeg(frame.color, self._quality)
                if data is None:
                    continue
                ns = int(frame.stamp_s * 1e9)
                self._write(
                    f"/camera/{cam}",
                    frame.stamp_s,
                    {
                        "timestamp": {"sec": ns // 1_000_000_000, "nsec": ns % 1_000_000_000},
                        "frame_id": cam,
                        "format": "jpeg",
                        "data": base64.b64encode(data).decode("ascii"),
                    },
                )

    def close(self) -> None:
        if not self._f.closed:
            self._w.finish()
            self._f.close()

    def __enter__(self) -> McapRecorder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_recorder(path: str | Path, images: bool = True) -> McapRecorder:
    if Path(path).suffix != ".mcap":
        raise ConfigError(f"MCAP 文件名应以 .mcap 结尾：{path}")
    return McapRecorder(path, images=images)
