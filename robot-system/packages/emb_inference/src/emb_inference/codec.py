"""观测 / 动作块与协议消息之间的编解码。

观测编码为数组：
- `joints/<臂>/position_rad`、`joints/<臂>/velocity_rad_s`（可选）、`joints/<臂>/effort_nm`（可选）
- `images/<相机>/color`（uint8）、`images/<相机>/depth_m`（float32，可选）
- `features/<名>`
字段：`stamp_s`、`joint_names`（{臂: [关节名]}）、`image_stamps`（{相机: stamp_s}）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from emb_core.errors import ProtocolError
from emb_core.types import ActionChunk, CameraFrame, JointState, Observation
from emb_inference.protocol import ACT, ACTION, Message


def observation_to_message(obs: Observation, msg_id: int) -> Message:
    arrays: dict[str, np.ndarray] = {}
    joint_names: dict[str, list[str]] = {}
    for arm, js in obs.joints.items():
        joint_names[arm] = list(js.names)
        arrays[f"joints/{arm}/position_rad"] = np.asarray(js.position_rad)
        if js.velocity_rad_s is not None:
            arrays[f"joints/{arm}/velocity_rad_s"] = np.asarray(js.velocity_rad_s)
        if js.effort_nm is not None:
            arrays[f"joints/{arm}/effort_nm"] = np.asarray(js.effort_nm)
    image_stamps: dict[str, float] = {}
    for cam, frame in obs.images.items():
        arrays[f"images/{cam}/color"] = np.asarray(frame.color)
        if frame.depth_m is not None:
            arrays[f"images/{cam}/depth_m"] = np.asarray(frame.depth_m)
        image_stamps[cam] = frame.stamp_s
    for key, value in obs.features.items():
        arrays[f"features/{key}"] = np.asarray(value)
    return Message(
        type=ACT,
        id=msg_id,
        fields={"stamp_s": obs.stamp_s, "joint_names": joint_names, "image_stamps": image_stamps},
        arrays=arrays,
    )


def message_to_observation(msg: Message) -> Observation:
    try:
        stamp = float(msg.fields["stamp_s"])
        joint_names: dict[str, list[str]] = dict(msg.fields.get("joint_names", {}))
        image_stamps: dict[str, float] = dict(msg.fields.get("image_stamps", {}))
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError(f"观测消息字段不合法：{exc}") from exc
    joints = {}
    for arm, names in joint_names.items():
        a = msg.arrays
        joints[arm] = JointState(
            names=tuple(names),
            position_rad=a[f"joints/{arm}/position_rad"],
            velocity_rad_s=a.get(f"joints/{arm}/velocity_rad_s"),
            effort_nm=a.get(f"joints/{arm}/effort_nm"),
            stamp_s=stamp,
        )
    images = {}
    for cam, cam_stamp in image_stamps.items():
        images[cam] = CameraFrame(
            color=msg.arrays[f"images/{cam}/color"],
            stamp_s=float(cam_stamp),
            frame_id=cam,
            depth_m=msg.arrays.get(f"images/{cam}/depth_m"),
        )
    features = {
        k[len("features/") :]: v for k, v in msg.arrays.items() if k.startswith("features/")
    }
    return Observation(stamp_s=stamp, joints=joints, images=images, features=features)


def chunk_to_message(
    chunk: ActionChunk, msg_id: int, extra: dict[str, Any] | None = None
) -> Message:
    fields: dict[str, Any] = {
        "stamp_s": chunk.stamp_s,
        "dt_s": chunk.dt_s,
        "names": list(chunk.names),
    }
    if extra:
        fields.update(extra)
    return Message(
        type=ACTION,
        id=msg_id,
        fields=fields,
        arrays={"positions_rad": np.asarray(chunk.positions_rad)},
    )


def message_to_chunk(msg: Message) -> ActionChunk:
    try:
        return ActionChunk(
            stamp_s=float(msg.fields["stamp_s"]),
            dt_s=float(msg.fields["dt_s"]),
            positions_rad=msg.arrays["positions_rad"],
            names=tuple(msg.fields["names"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError(f"动作消息不合法：{exc}") from exc
