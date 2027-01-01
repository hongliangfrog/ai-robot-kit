"""单点登录（企业待办 E3）：OIDC 授权码流程 + JWT 校验 + 角色映射（标准库实现）。

    sso = OidcClient(issuer="https://sso.example.com", client_id="robot-console", client_secret_env="EMB_OIDC_SECRET",
                     redirect_uri="https://robot-01.local:8080/sso/callback",
                     role_claim="groups", role_map={"robot-admins": "admin", "nurses": "user"})
    url, state = sso.authorize_url()          # 浏览器跳转
    claims = sso.exchange(code, state)        # 回调：换 token、验签、验 iss/aud/exp/nonce
    role = sso.role_of(claims)                # 映射到本地角色（accounts.ROLES），没有映射 → 拒绝

- 签名：RS256（从 JWKS 取公钥，按 `kid`，纯 Python 模幂验证 PKCS#1 v1.5）或 HS256（client_secret）；
- 校验：`iss`、`aud`（含 client_id）、`exp`（允许 60 s 时钟偏差）、`nbf`、`nonce`（防重放）；
- `state` 一次性、10 分钟过期（防 CSRF）；
- 网络请求（发现文档、JWKS、token 端点）通过可注入的 `http` 函数；只允许 https。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

HttpFn = Callable[[str, bytes | None, Mapping[str, str]], bytes]
_SHA256_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")


def b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def b64url_encode(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _default_http(url: str, body: bytes | None, headers: Mapping[str, str]) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"SSO 只允许 https：{url}")
    req = urllib.request.Request(
        url, data=body, headers=dict(headers), method="POST" if body else "GET"
    )
    with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310（已限制 https）
        data: bytes = r.read()
        return data


def verify_rs256(signing_input: bytes, sig: bytes, n: int, e: int) -> bool:
    k = (n.bit_length() + 7) // 8
    if len(sig) != k:
        return False
    m = pow(int.from_bytes(sig, "big"), e, n).to_bytes(k, "big")
    digest = hashlib.sha256(signing_input).digest()
    expected = (
        b"\x00\x01"
        + b"\xff" * (k - 3 - len(_SHA256_PREFIX) - len(digest))
        + b"\x00"
        + _SHA256_PREFIX
        + digest
    )
    return hmac.compare_digest(m, expected)


class JwtError(Exception):
    pass


def decode_jwt(
    token: str,
    keys: Mapping[str, Any],
    audience: str,
    issuer: str,
    nonce: str | None = None,
    leeway_s: float = 60.0,
    now: float | None = None,
    hs_secret: bytes | None = None,
) -> dict[str, Any]:
    try:
        h64, p64, s64 = token.split(".")
        header = json.loads(b64url_decode(h64))
        claims = json.loads(b64url_decode(p64))
        sig = b64url_decode(s64)
    except (ValueError, json.JSONDecodeError) as exc:
        raise JwtError(f"JWT 格式错误：{exc}") from exc
    alg = header.get("alg")
    si = f"{h64}.{p64}".encode()
    if alg == "RS256":
        k = keys.get(header.get("kid", ""))
        if k is None:
            raise JwtError("找不到签名公钥（kid）")
        if not verify_rs256(si, sig, int(k["n"]), int(k["e"])):
            raise JwtError("签名无效")
    elif alg == "HS256" and hs_secret:
        if not hmac.compare_digest(sig, hmac.new(hs_secret, si, hashlib.sha256).digest()):
            raise JwtError("签名无效")
    else:
        raise JwtError(f"不支持的签名算法 {alg!r}")  # 明确拒绝 alg=none
    t = time.time() if now is None else now
    if claims.get("iss") != issuer:
        raise JwtError("iss 不匹配")
    aud = claims.get("aud")
    if audience not in (aud if isinstance(aud, list) else [aud]):
        raise JwtError("aud 不匹配")
    if float(claims.get("exp", 0)) + leeway_s < t:
        raise JwtError("已过期")
    if float(claims.get("nbf", 0)) - leeway_s > t:
        raise JwtError("尚未生效")
    if nonce is not None and claims.get("nonce") != nonce:
        raise JwtError("nonce 不匹配")
    return dict(claims)


def jwk_to_int(jwk: Mapping[str, str]) -> dict[str, int]:
    return {
        "n": int.from_bytes(b64url_decode(jwk["n"]), "big"),
        "e": int.from_bytes(b64url_decode(jwk["e"]), "big"),
    }


@dataclass
class OidcClient:
    issuer: str
    client_id: str
    redirect_uri: str
    client_secret_env: str = "EMB_OIDC_SECRET"
    scope: str = "openid profile email"
    role_claim: str = "groups"
    role_map: Mapping[str, str] = field(default_factory=dict)
    http: HttpFn = _default_http
    _meta: dict[str, Any] = field(default_factory=dict)
    _keys: dict[str, Any] = field(default_factory=dict)
    _pending: dict[str, tuple[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.issuer.startswith("https://"):
            raise ValueError("issuer 必须是 https")

    def discover(self) -> dict[str, Any]:
        if not self._meta:
            self._meta = json.loads(
                self.http(self.issuer.rstrip("/") + "/.well-known/openid-configuration", None, {})
            )
            if self._meta.get("issuer") != self.issuer:
                raise JwtError("发现文档的 issuer 不一致")
        return self._meta

    def jwks(self, refresh: bool = False) -> dict[str, Any]:
        if refresh or not self._keys:
            d = json.loads(self.http(self.discover()["jwks_uri"], None, {}))
            self._keys = {
                k["kid"]: jwk_to_int(k) for k in d.get("keys", []) if k.get("kty") == "RSA"
            }
        return self._keys

    def authorize_url(self) -> tuple[str, str]:
        state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        now = time.time()
        self._pending = {k: v for k, v in self._pending.items() if now - v[1] < 600}
        self._pending[state] = (nonce, now)
        q = urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": self.client_id,
                "redirect_uri": self.redirect_uri,
                "scope": self.scope,
                "state": state,
                "nonce": nonce,
            }
        )
        return f"{self.discover()['authorization_endpoint']}?{q}", state

    def exchange(self, code: str, state: str) -> dict[str, Any]:
        pend = self._pending.pop(state, None)
        if pend is None or time.time() - pend[1] > 600:
            raise JwtError("state 无效或已过期")
        secret = os.environ.get(self.client_secret_env, "")
        body = urllib.parse.urlencode(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self.redirect_uri,
                "client_id": self.client_id,
                "client_secret": secret,
            }
        ).encode()
        tok = json.loads(
            self.http(
                self.discover()["token_endpoint"],
                body,
                {"Content-Type": "application/x-www-form-urlencoded"},
            )
        )
        idt = tok.get("id_token")
        if not idt:
            raise JwtError("没有 id_token")
        try:
            return decode_jwt(
                idt,
                self.jwks(),
                self.client_id,
                self.issuer,
                pend[0],
                hs_secret=secret.encode() if secret else None,
            )
        except JwtError as exc:
            if "kid" in str(exc):
                return decode_jwt(
                    idt, self.jwks(refresh=True), self.client_id, self.issuer, pend[0]
                )
            raise

    def role_of(self, claims: Mapping[str, Any]) -> str | None:
        from emb_apps.accounts import ROLES

        v = claims.get(self.role_claim, [])
        groups = v if isinstance(v, list) else [v]
        rank = {r: i for i, r in enumerate(ROLES)}
        roles = [
            self.role_map[g] for g in groups if g in self.role_map and self.role_map[g] in rank
        ]
        return max(roles, key=lambda r: rank[r]) if roles else None
