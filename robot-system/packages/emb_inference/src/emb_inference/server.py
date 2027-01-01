"""策略推理服务端。

    server = PolicyServer(policy, host="127.0.0.1", port=7450, token=os.environ.get("EMB_INFERENCE_TOKEN", ""))
    server.serve_forever()        # 或 start_background() 在后台线程运行

- 每个连接一个线程；策略调用用锁串行化（策略通常不是线程安全的）。
- 握手必须先完成：校验协议版本和共享令牌（`hmac.compare_digest`）。
- 默认只监听 127.0.0.1。跨网络使用时传 `ssl_context`（`emb_core.tls.server_context`，可选 mTLS），
  或走 SSH 隧道 / VPN（ADR-0007）。
"""

from __future__ import annotations

import hmac
import socketserver
import threading
import time
from dataclasses import asdict
from typing import Any

from emb_core.errors import EmbError, ProtocolError
from emb_core.interfaces import Policy
from emb_core.log import get_logger
from emb_inference.codec import chunk_to_message, message_to_observation
from emb_inference.protocol import (
    ACT,
    HELLO,
    HELLO_OK,
    PROTOCOL_VERSION,
    RESET,
    RESET_OK,
    Message,
    error_message,
    jsonable,
    recv_message,
    send_message,
)

_log = get_logger(__name__)


class _Handler(socketserver.BaseRequestHandler):
    server: _TCPServer

    def handle(self) -> None:
        sock = self.request
        peer = self.client_address
        try:
            hello = recv_message(sock)
            if hello.type != HELLO:
                send_message(sock, error_message(hello.id, "需要先握手"))
                return
            if int(hello.fields.get("version", -1)) != PROTOCOL_VERSION:
                send_message(
                    sock, error_message(hello.id, f"协议版本不匹配，服务端为 {PROTOCOL_VERSION}")
                )
                return
            token = str(hello.fields.get("token", ""))
            if not hmac.compare_digest(token.encode(), self.server.token.encode()):
                _log.warning("令牌错误，拒绝连接", extra={"fields": {"peer": str(peer)}})
                send_message(sock, error_message(hello.id, "令牌错误"))
                return
            send_message(sock, Message(type=HELLO_OK, id=hello.id, fields=self.server.info))
            while True:
                msg = recv_message(sock)
                send_message(sock, self.server.dispatch(msg))
        except ProtocolError as exc:
            if "连接已关闭" not in str(exc):
                _log.warning(
                    "协议错误，断开连接", extra={"fields": {"peer": str(peer), "error": str(exc)}}
                )
        except OSError:
            pass


class _TCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], policy: Policy, token: str) -> None:
        super().__init__(addr, _Handler)
        self.policy = policy
        self.token = token
        self.lock = threading.Lock()
        self.info: dict[str, Any] = {
            "version": PROTOCOL_VERSION,
            "spec": jsonable(asdict(policy.spec)),
        }

    def dispatch(self, msg: Message) -> Message:
        try:
            if msg.type == RESET:
                with self.lock:
                    self.policy.reset()
                return Message(type=RESET_OK, id=msg.id)
            if msg.type == ACT:
                obs = message_to_observation(msg)
                t0 = time.perf_counter()
                with self.lock:
                    chunk = self.policy.act(obs)
                return chunk_to_message(chunk, msg.id, {"infer_s": time.perf_counter() - t0})
            return error_message(msg.id, f"未知消息类型 {msg.type}")
        except EmbError as exc:
            return error_message(msg.id, f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # 策略内部异常不能让服务端崩溃
            _log.exception("策略执行异常")
            return error_message(msg.id, f"策略异常：{type(exc).__name__}: {exc}")


class PolicyServer:
    """把任意 `Policy` 暴露为推理服务。"""

    def __init__(
        self,
        policy: Policy,
        host: str = "127.0.0.1",
        port: int = 7450,
        token: str = "",
        ssl_context: Any = None,
    ) -> None:
        local = host in ("127.0.0.1", "localhost", "::1")
        if not local and not token:
            _log.warning("服务监听非本机地址且未设置令牌：任何能访问该端口的人都能调用策略")
        if not local and ssl_context is None:
            _log.warning(
                "服务监听非本机地址且未启用 TLS：令牌和观测以明文传输（用 --tls-cert/--tls-key 启用）"
            )
        self._server = _TCPServer((host, int(port)), policy, token)
        if ssl_context is not None:
            from emb_core.tls import wrap_server

            wrap_server(self._server, ssl_context)
        self.tls = ssl_context is not None
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    def serve_forever(self) -> None:
        _log.info("推理服务启动", extra={"fields": {"address": self.address}})
        self._server.serve_forever(poll_interval=0.1)

    def start_background(self) -> None:
        self._thread = threading.Thread(
            target=self.serve_forever, name="policy-server", daemon=True
        )
        self._thread.start()

    def shutdown(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def __enter__(self) -> PolicyServer:
        self.start_background()
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()
