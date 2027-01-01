"""推理协议 v1：带长度前缀的 TCP 帧（ADR-0007）。

帧格式::

    帧头 16 字节（大端）：magic b"EMBI" | version u8 | 保留 3 字节 | header_len u32 | payload_len u32
    JSON 头（UTF-8）：{"type": str, "id": int, "arrays": [{"name","dtype","shape","offset","nbytes"}], ...}
    负载：数组按 C 顺序、小端字节序依次拼接

安全约束：
- dtype 白名单，**不使用 pickle**；
- 帧头与负载有大小上限，超限立即断开；
- 数组的 offset / nbytes / shape 与 dtype 必须自洽，否则拒绝。
"""

from __future__ import annotations

import json
import socket
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.errors import ProtocolError

PROTOCOL_VERSION = 1
MAGIC = b"EMBI"
_PREFIX = struct.Struct(">4sB3xII")
PREFIX_SIZE = _PREFIX.size

MAX_HEADER_BYTES = 1 << 20  # 1 MiB
MAX_PAYLOAD_BYTES = 64 << 20  # 64 MiB

ALLOWED_DTYPES: dict[str, np.dtype[Any]] = {
    "uint8": np.dtype("<u1"),
    "float32": np.dtype("<f4"),
    "float64": np.dtype("<f8"),
    "int64": np.dtype("<i8"),
}

# 消息类型
HELLO = "hello"
HELLO_OK = "hello_ok"
ACT = "act"
ACTION = "action"
RESET = "reset"
RESET_OK = "reset_ok"
ERROR = "error"


@dataclass
class Message:
    """一条协议消息：JSON 字段 + 命名数组。"""

    type: str
    id: int = 0
    fields: dict[str, Any] = field(default_factory=dict)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)


def encode(msg: Message) -> bytes:
    """编码为一帧。"""
    specs: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for name, arr in msg.arrays.items():
        a = np.asarray(arr)
        dtype_name = a.dtype.name
        if dtype_name not in ALLOWED_DTYPES:
            raise ProtocolError(
                f"数组 {name} 的 dtype {dtype_name} 不在白名单 {list(ALLOWED_DTYPES)}"
            )
        data = np.ascontiguousarray(a, dtype=ALLOWED_DTYPES[dtype_name]).tobytes()
        specs.append(
            {
                "name": name,
                "dtype": dtype_name,
                "shape": list(a.shape),
                "offset": offset,
                "nbytes": len(data),
            }
        )
        chunks.append(data)
        offset += len(data)
    header = dict(msg.fields)
    header.update({"type": msg.type, "id": int(msg.id), "arrays": specs})
    header_bytes = json.dumps(header, ensure_ascii=False, allow_nan=False).encode("utf-8")
    payload = b"".join(chunks)
    if len(header_bytes) > MAX_HEADER_BYTES or len(payload) > MAX_PAYLOAD_BYTES:
        raise ProtocolError("消息超过大小上限")
    return (
        _PREFIX.pack(MAGIC, PROTOCOL_VERSION, len(header_bytes), len(payload))
        + header_bytes
        + payload
    )


def decode_prefix(prefix: bytes) -> tuple[int, int]:
    """解析帧头，返回 (header_len, payload_len)。"""
    if len(prefix) != PREFIX_SIZE:
        raise ProtocolError("帧头长度错误")
    magic, version, header_len, payload_len = _PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise ProtocolError(f"magic 错误：{magic!r}")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"协议版本不匹配：对端 {version}，本端 {PROTOCOL_VERSION}")
    if header_len > MAX_HEADER_BYTES or payload_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"帧超过大小上限：header={header_len} payload={payload_len}")
    return int(header_len), int(payload_len)


def decode_body(header_bytes: bytes, payload: bytes) -> Message:
    """解析 JSON 头与负载。"""
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"JSON 头解析失败：{exc}") from exc
    if not isinstance(header, dict) or not isinstance(header.get("type"), str):
        raise ProtocolError("JSON 头缺少 type")
    specs = header.pop("arrays", [])
    if not isinstance(specs, list):
        raise ProtocolError("arrays 必须是列表")
    arrays: dict[str, np.ndarray] = {}
    for spec in specs:
        try:
            name = str(spec["name"])
            dtype = ALLOWED_DTYPES[str(spec["dtype"])]
            shape = tuple(int(s) for s in spec["shape"])
            offset = int(spec["offset"])
            nbytes = int(spec["nbytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolError(f"数组描述不合法：{spec!r}") from exc
        if any(s < 0 for s in shape) or offset < 0 or nbytes < 0:
            raise ProtocolError(f"数组 {name} 的描述含负数")
        expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if expected != nbytes or offset + nbytes > len(payload):
            raise ProtocolError(f"数组 {name} 的大小与描述不一致")
        arrays[name] = (
            np.frombuffer(payload, dtype=dtype, count=expected // dtype.itemsize, offset=offset)
            .reshape(shape)
            .copy()
        )
    msg_type = header.pop("type")
    msg_id = int(header.pop("id", 0))
    return Message(type=msg_type, id=msg_id, fields=header, arrays=arrays)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ProtocolError("连接已关闭")
        buf.extend(chunk)
    return bytes(buf)


def send_message(sock: socket.socket, msg: Message) -> None:
    sock.sendall(encode(msg))


def recv_message(sock: socket.socket) -> Message:
    header_len, payload_len = decode_prefix(_recv_exact(sock, PREFIX_SIZE))
    header = _recv_exact(sock, header_len)
    payload = _recv_exact(sock, payload_len) if payload_len else b""
    return decode_body(header, payload)


def error_message(msg_id: int, reason: str) -> Message:
    return Message(type=ERROR, id=msg_id, fields={"reason": reason})


def check_reply(msg: Message, expected_type: str, expected_id: int) -> Message:
    """校验回复类型与 id；对端返回 error 时抛 ProtocolError。"""
    if msg.type == ERROR:
        raise ProtocolError(f"服务端返回错误：{msg.fields.get('reason', '')}")
    if msg.type != expected_type:
        raise ProtocolError(f"期望 {expected_type}，收到 {msg.type}")
    if msg.id != expected_id:
        raise ProtocolError(f"回复 id 不匹配：期望 {expected_id}，收到 {msg.id}")
    return msg


def jsonable(value: Mapping[str, Any]) -> dict[str, Any]:
    """确保字段可 JSON 序列化（numpy 标量转 Python 类型）。"""
    out: dict[str, Any] = json.loads(
        json.dumps(dict(value), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    )
    return out
