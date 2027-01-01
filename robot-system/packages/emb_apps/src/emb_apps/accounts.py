"""多用户账号与权限（能力盘点 §不具备 7：不支持多人账号；§9：只有一个共享令牌）。

角色（最小权限）：
| 角色 | 能做 |
|---|---|
| viewer | 看状态、地图、事件 |
| user | + 下任务、回答追问、取消自己的任务、急停（**急停任何人都能按**） |
| operator | + 暂停 / 继续、复位、重新定位、例行任务、地图变更确认、远程接管 |
| admin | + 用户管理、OTA 升级、导出诊断包 |

- 口令用 PBKDF2-HMAC-SHA256（20 万次迭代、16 字节盐）存储，常量时间比较；
- 登录换**会话令牌**（随机 32 字节，默认 12 h 过期），请求头 `Authorization: Bearer <会话令牌>`；
- 连续失败 5 次锁定 5 分钟（防爆破）；
- 旧的共享令牌（`EMB_ROBOT_TOKEN`）仍可用，等同 admin（兼容已有部署；建议建账号后移除）；
- 用户库 JSON，文件权限 0600，原子写。审计日志：登录、权限拒绝、用户变更（`audit` 列表 + 可选回调）。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROLES = ("viewer", "user", "operator", "admin")
_RANK = {r: i for i, r in enumerate(ROLES)}
_ITER = 200_000


def _hash(password: str, salt: bytes, iterations: int = _ITER) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()


@dataclass
class User:
    name: str
    role: str
    salt: str
    pw_hash: str
    iterations: int = _ITER
    created_s: float = field(default_factory=time.time)
    disabled: bool = False


@dataclass
class Session:
    token: str
    user: str
    role: str
    expires_s: float


class AuthError(Exception):
    """认证失败（401）。"""


class Forbidden(Exception):
    """权限不足（403）。"""


class Accounts:
    def __init__(
        self,
        path: str | Path | None = None,
        session_ttl_s: float = 12 * 3600.0,
        legacy_token: str = "",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = Path(path) if path else None
        self.session_ttl_s = float(session_ttl_s)
        self.legacy_token = legacy_token
        self.clock = clock
        self.users: dict[str, User] = {}
        self._sessions: dict[str, Session] = {}
        self._fails: dict[str, list[float]] = {}
        self.audit: list[dict[str, Any]] = []
        self.on_audit: Callable[[dict[str, Any]], None] | None = None
        if self.path is not None and self.path.is_file():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.users = {u["name"]: User(**u) for u in d.get("users", [])}

    # ---------------------------------------------------------------- 持久化 / 审计

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {"users": [asdict(u) for u in self.users.values()]}, f, ensure_ascii=False, indent=1
            )
        os.replace(tmp, self.path)

    def _audit(self, event: str, **kw: Any) -> None:
        e = {"t": round(self.clock(), 3), "event": event, **kw}
        self.audit.append(e)
        del self.audit[:-1000]
        if self.on_audit is not None:
            self.on_audit(e)

    # ---------------------------------------------------------------- 用户

    @property
    def enabled(self) -> bool:
        """有账号时启用账号认证；没有账号时只用共享令牌（旧行为）。"""
        return bool(self.users)

    def add_user(self, name: str, password: str, role: str, by: str = "setup") -> User:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]{2,32}", name):
            raise ValueError("用户名只能是 2 ~ 32 位字母、数字、_ . -")
        if role not in ROLES:
            raise ValueError(f"角色应为 {ROLES}")
        if len(password) < 8:
            raise ValueError("口令至少 8 位")
        if name in self.users:
            raise ValueError(f"用户 {name} 已存在")
        salt = secrets.token_bytes(16)
        u = User(name, role, salt.hex(), _hash(password, salt))
        self.users[name] = u
        self._save()
        self._audit("user_added", user=name, role=role, by=by)
        return u

    def set_role(self, name: str, role: str, by: str) -> None:
        if role not in ROLES:
            raise ValueError(f"角色应为 {ROLES}")
        u = self.users[name]
        if (
            u.role == "admin"
            and role != "admin"
            and sum(1 for x in self.users.values() if x.role == "admin") <= 1
        ):
            raise ValueError("至少保留一个管理员")
        u.role = role
        for s in self._sessions.values():
            if s.user == name:
                s.role = role
        self._save()
        self._audit("role_changed", user=name, role=role, by=by)

    def remove_user(self, name: str, by: str) -> None:
        u = self.users[name]
        if u.role == "admin" and sum(1 for x in self.users.values() if x.role == "admin") <= 1:
            raise ValueError("至少保留一个管理员")
        del self.users[name]
        self._sessions = {k: s for k, s in self._sessions.items() if s.user != name}
        self._save()
        self._audit("user_removed", user=name, by=by)

    def change_password(self, name: str, old: str, new: str) -> None:
        self._verify(name, old)
        if len(new) < 8:
            raise ValueError("口令至少 8 位")
        u = self.users[name]
        salt = secrets.token_bytes(16)
        u.salt, u.pw_hash, u.iterations = salt.hex(), _hash(new, salt), _ITER
        self._sessions = {k: s for k, s in self._sessions.items() if s.user != name}
        self._save()
        self._audit("password_changed", user=name)

    # ---------------------------------------------------------------- 登录 / 会话

    def _verify(self, name: str, password: str) -> User:
        now = self.clock()
        recent = [t for t in self._fails.get(name, []) if now - t < 300]
        self._fails[name] = recent
        if len(recent) >= 5:
            self._audit("login_locked", user=name)
            raise AuthError("失败次数过多，5 分钟后再试")
        u = self.users.get(name)
        ok = False
        if u is not None and not u.disabled:
            ok = hmac.compare_digest(
                _hash(password, bytes.fromhex(u.salt), u.iterations), u.pw_hash
            )
        else:
            _hash(password, b"0" * 16)  # 不存在的用户也做一次哈希，避免时间侧信道
        if not ok or u is None:
            self._fails[name].append(now)
            self._audit("login_failed", user=name)
            raise AuthError("用户名或口令错误")
        self._fails.pop(name, None)
        return u

    def login(self, name: str, password: str) -> Session:
        u = self._verify(name, password)
        s = Session(secrets.token_urlsafe(32), u.name, u.role, self.clock() + self.session_ttl_s)
        self._sessions[s.token] = s
        self._audit("login", user=u.name)
        return s

    def logout(self, token: str) -> None:
        self._sessions.pop(token, None)

    def authenticate(self, bearer: str) -> Session:
        """请求令牌 → 会话。共享令牌等同 admin。"""
        if self.legacy_token and hmac.compare_digest(bearer.encode(), self.legacy_token.encode()):
            return Session(bearer, "token", "admin", float("inf"))
        if not self.enabled and not self.legacy_token:
            return Session("", "local", "admin", float("inf"))  # 本机无令牌模式（只监听 127.0.0.1）
        s = self._sessions.get(bearer)
        if s is None or self.clock() > s.expires_s:
            self._sessions.pop(bearer, None)
            raise AuthError("未登录或会话已过期")
        return s

    def require(self, session: Session, role: str) -> None:
        if _RANK[session.role] < _RANK[role]:
            self._audit("forbidden", user=session.user, need=role)
            raise Forbidden(f"需要 {role} 权限")


# 每个 API 需要的最低角色（服务端统一检查）
PERMISSIONS: dict[tuple[str, str], str] = {
    ("GET", "/status"): "viewer",
    ("GET", "/map"): "viewer",
    ("GET", "/events"): "viewer",
    ("GET", "/places"): "viewer",
    ("GET", "/world"): "viewer",
    ("GET", "/errors"): "viewer",
    ("GET", "/events/stream"): "viewer",
    ("GET", "/routines"): "viewer",
    ("GET", "/me"): "viewer",
    ("GET", "/metrics"): "operator",
    ("GET", "/traces"): "operator",
    ("GET", "/data/stats"): "operator",
    ("GET", "/map/changes"): "operator",
    ("GET", "/notifications"): "user",
    ("POST", "/tasks"): "user",
    ("POST", "/answer"): "user",
    ("POST", "/estop"): "viewer",
    ("POST", "/tasks/retry"): "user",
    ("DELETE", "/tasks"): "user",
    ("POST", "/pause"): "operator",
    ("POST", "/resume"): "operator",
    ("POST", "/reset"): "operator",
    ("POST", "/relocalize"): "operator",
    ("POST", "/routines"): "operator",
    ("DELETE", "/routines"): "operator",
    ("POST", "/map/changes/apply"): "operator",
    ("POST", "/floor/arrived"): "user",
    ("GET", "/floors"): "viewer",
    ("POST", "/routines/enable"): "operator",
    ("POST", "/routines/disable"): "operator",
    ("POST", "/users/role"): "admin",
    ("POST", "/takeover/start"): "operator",
    ("POST", "/takeover/cmd"): "operator",
    ("POST", "/takeover/end"): "operator",
    ("GET", "/users"): "admin",
    ("POST", "/users"): "admin",
    ("DELETE", "/users"): "admin",
    ("POST", "/ota/check"): "admin",
    ("POST", "/ota/apply"): "admin",
    ("POST", "/ota/rollback"): "admin",
    ("GET", "/ota"): "admin",
    ("GET", "/diagnostics"): "admin",
    ("GET", "/setup"): "operator",
    ("POST", "/setup"): "operator",
    # 产品待办 2026-09-29
    ("GET", "/admin"): "viewer",
    ("GET", "/interrupted"): "user",
    ("POST", "/interrupted"): "operator",
    ("GET", "/zones"): "viewer",
    ("POST", "/zones"): "operator",
    ("DELETE", "/zones"): "operator",
    ("GET", "/privacy"): "user",
    ("POST", "/privacy"): "operator",
    ("POST", "/privacy/export"): "admin",
    ("POST", "/privacy/delete"): "admin",
    ("GET", "/resources"): "operator",
    ("POST", "/retention/run"): "admin",
    ("GET", "/energy"): "operator",
    ("GET", "/config/history"): "admin",
    ("GET", "/config"): "admin",
    ("POST", "/teach/start"): "operator",
    ("POST", "/teach/capture"): "operator",
    ("POST", "/teach/finish"): "operator",
    # 企业待办
    ("GET", "/audit/verify"): "admin",
    ("GET", "/audit/export"): "admin",
    ("GET", "/reports/sla"): "operator",
    ("GET", "/integrations"): "admin",
    ("POST", "/integrations/redeliver"): "admin",
}


def required_role(method: str, path: str) -> str:
    """路径模板匹配：/tasks/<id>/retry → /tasks/retry；/tasks/<id> → /tasks；/routines/<id> → /routines。"""
    parts = [p for p in path.split("/") if p]
    key = "/" + "/".join(parts)
    if (method, key) in PERMISSIONS:
        return PERMISSIONS[(method, key)]
    if len(parts) >= 3 and parts[0] in ("tasks", "routines", "users"):
        key = f"/{parts[0]}/{parts[2]}"
    elif len(parts) >= 2 and parts[0] in ("tasks", "routines", "users", "zones", "config"):
        key = f"/{parts[0]}"
    return PERMISSIONS.get((method, key), "admin")  # 未登记的路径默认最严格
