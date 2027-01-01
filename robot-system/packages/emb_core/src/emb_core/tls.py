"""TLS 配置（能力盘点 §不具备 9：推理服务 / 机器人服务没有 TLS）。

标准库 `ssl`：
- `server_context(cert, key, client_ca=None)`：TLS 1.2+，禁用压缩与旧协议；给 `client_ca` 时要求客户端证书（mTLS，
  机队 / 推理服务推荐：只有持有设备证书的机器人能连）；
- `client_context(ca=None, cert=None, key=None, check_hostname=True)`：校验服务端证书；可带客户端证书；
- `wrap_server(server, ctx)`：把 `socketserver` / `http.server` 的监听 socket 包成 TLS。

证书由部署方生成（`deploy/gen_certs.sh`：本地 CA → 服务端证书 → 设备证书），仓库不含任何私钥。
"""

from __future__ import annotations

import ssl
from pathlib import Path
from typing import Any

from emb_core.errors import ConfigError


def _need(path: str | Path | None, what: str) -> str:
    if not path:
        raise ConfigError(f"缺少 {what}")
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"{what} 不存在：{p}")
    return str(p)


def server_context(
    cert: str | Path, key: str | Path, client_ca: str | Path | None = None
) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.options |= ssl.OP_NO_COMPRESSION
    ctx.load_cert_chain(_need(cert, "服务端证书"), _need(key, "服务端私钥"))
    if client_ca:
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(_need(client_ca, "客户端 CA"))
    return ctx


def client_context(
    ca: str | Path | None = None,
    cert: str | Path | None = None,
    key: str | Path | None = None,
    check_hostname: bool = True,
) -> ssl.SSLContext:
    ctx = ssl.create_default_context(cafile=_need(ca, "CA 证书") if ca else None)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = bool(check_hostname)
    if cert:
        ctx.load_cert_chain(_need(cert, "客户端证书"), _need(key, "客户端私钥") if key else None)
    return ctx


def wrap_server(server: Any, ctx: ssl.SSLContext) -> Any:
    """在 `serve_forever` 之前调用。握手在每个连接的处理线程里进行（`do_handshake_on_connect=False` 避免阻塞 accept）。"""
    server.socket = ctx.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    return server
