"""策略推理客户端。"""

from __future__ import annotations

import itertools
import socket
import time
from typing import Any

from emb_core.errors import ProtocolError
from emb_core.types import ActionChunk, Observation
from emb_inference.codec import message_to_chunk, observation_to_message
from emb_inference.protocol import (
    ACTION,
    HELLO,
    HELLO_OK,
    PROTOCOL_VERSION,
    RESET,
    RESET_OK,
    Message,
    check_reply,
    recv_message,
    send_message,
)


class PolicyClient:
    """同步客户端：一问一答。连接断开后下次调用自动重连一次。"""

    def __init__(
        self, host: str = "127.0.0.1", port: int = 7450, token: str = "", timeout_s: float = 5.0
    ) -> None:
        self.host = host
        self.port = int(port)
        self._token = token
        self._timeout = float(timeout_s)
        self._sock: socket.socket | None = None
        self._ids = itertools.count(1)
        self.server_info: dict[str, Any] = {}
        self.last_round_trip_s = 0.0
        # TLS（emb_core.tls.client_context）；None = 明文（只应在本机 / 隧道内使用）
        self.ssl_context: Any = None

    def connect(self) -> dict[str, Any]:
        """连接并握手，返回服务端信息（含策略规格）。"""
        self.close()
        raw = socket.create_connection((self.host, self.port), timeout=self._timeout)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock = (
            self.ssl_context.wrap_socket(raw, server_hostname=self.host)
            if self.ssl_context is not None
            else raw
        )
        self._sock = sock
        msg_id = next(self._ids)
        send_message(
            sock,
            Message(
                type=HELLO, id=msg_id, fields={"version": PROTOCOL_VERSION, "token": self._token}
            ),
        )
        reply = check_reply(recv_message(sock), HELLO_OK, msg_id)
        self.server_info = dict(reply.fields)
        return self.server_info

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _call(self, msg: Message, expected: str) -> Message:
        for attempt in range(2):
            if self._sock is None:
                self.connect()
            sock = self._sock
            if sock is None:
                raise ProtocolError("连接失败")
            try:
                t0 = time.perf_counter()
                send_message(sock, msg)
                reply = recv_message(sock)
                self.last_round_trip_s = time.perf_counter() - t0
                return check_reply(reply, expected, msg.id)
            except (OSError, ProtocolError) as exc:
                self.close()
                if attempt == 1 or (
                    isinstance(exc, ProtocolError) and "服务端返回错误" in str(exc)
                ):
                    raise
        raise ProtocolError("unreachable")

    def reset(self) -> None:
        self._call(Message(type=RESET, id=next(self._ids)), RESET_OK)

    def act(self, obs: Observation) -> ActionChunk:
        reply = self._call(observation_to_message(obs, next(self._ids)), ACTION)
        return message_to_chunk(reply)

    def __enter__(self) -> PolicyClient:
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
