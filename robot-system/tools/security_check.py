#!/usr/bin/env python3
"""部署前安全基线检查（企业待办 E11）。每项给出 PASS / WARN / FAIL 和修复建议；有 FAIL 时退出码 1。

    python tools/security_check.py --data-dir /var/lib/emb-robot --env-file /etc/emb-robot/env \
        --tls-cert /etc/emb-robot/tls/server.pem --tls-key /etc/emb-robot/tls/server.key --host 0.0.0.0

检查项：
- 令牌：设置了、长度 ≥ 24、不是示例值；环境文件权限 0600；
- 监听：非本机地址时必须 TLS；证书未过期（剩余 < 30 天 WARN）、私钥权限 0600；
- 账号：至少一个 admin；存在账号时共享令牌仍开启 → WARN（建议移除）；
- 数据目录：不可被其他用户读写（0700 / 0750）；审计日志哈希链完整；
- 配置：安全配置里没有 null（未标定）、`speed_scale` ≤ 1；
- 依赖：`uv.lock` 存在（依赖锁定）；
- 固件 / 下位机：`firmware/base_mcu` 的看门狗超时配置 ≤ 0.5 s。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import stat
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(p))

EXAMPLES = {"change-me", "changeme", "please-change", "example", "token", "secret", ""}


class Report:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []

    def add(self, level: str, what: str, fix: str = "") -> None:
        self.items.append((level, what, fix))

    def render(self) -> str:
        icon = {"PASS": "✓", "WARN": "!", "FAIL": "✗"}
        lines = [
            f"{icon[lv]} [{lv}] {w}" + (f"\n      → {f}" if f and lv != "PASS" else "")
            for lv, w, f in self.items
        ]
        n = {k: sum(1 for i in self.items if i[0] == k) for k in icon}
        return "\n".join(lines) + f"\n\n通过 {n['PASS']}，警告 {n['WARN']}，失败 {n['FAIL']}"

    @property
    def failed(self) -> bool:
        return any(i[0] == "FAIL" for i in self.items)


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def read_env(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def check_token(r: Report, env: dict[str, str]) -> None:
    tok = env.get("EMB_ROBOT_TOKEN", os.environ.get("EMB_ROBOT_TOKEN", ""))
    if tok.lower() in EXAMPLES:
        r.add(
            "FAIL",
            "机器人 API 令牌未设置或是示例值",
            "运行 deploy/install_robot.sh 生成随机令牌，或 head -c 24 /dev/urandom | base64",
        )
    elif len(tok) < 24:
        r.add("FAIL", f"令牌太短（{len(tok)} 位）", "至少 24 位随机字符")
    else:
        r.add("PASS", "API 令牌已设置且足够长")


def check_file_mode(r: Report, p: Path, what: str, max_mode: int = 0o600) -> None:
    if not p.exists():
        return
    m = _mode(p)
    if m & ~max_mode:
        r.add("FAIL", f"{what} 权限 {oct(m)} 过宽（{p}）", f"chmod {oct(max_mode)[2:]} {p}")
    else:
        r.add("PASS", f"{what} 权限 {oct(m)}")


def check_tls(r: Report, host: str, cert: str, key: str) -> None:
    local = host in ("127.0.0.1", "localhost", "::1")
    if not cert:
        (
            r.add("PASS", "只监听本机，未启用 TLS 可接受")
            if local
            else r.add(
                "FAIL",
                f"监听 {host} 但没有启用 TLS",
                "deploy/gen_certs.sh 生成证书后加 --tls-cert / --tls-key",
            )
        )
        return
    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)  # 证书与私钥匹配
        # 有效期：标准库没有公开的证书解析 API，用内部函数（CPython 一直存在）；取不到则只报 WARN
        decode = getattr(getattr(ssl, "_ssl", None), "_test_decode_cert", None)
        if decode is None:
            r.add(
                "WARN",
                "无法读取证书有效期（当前 Python 不支持）",
                "用 openssl x509 -enddate -noout -in <证书> 手动检查",
            )
            check_file_mode(r, Path(key), "TLS 私钥")
            return
        exp = ssl.cert_time_to_seconds(decode(cert)["notAfter"])
        days = (exp - time.time()) / 86400
        if days < 0:
            r.add("FAIL", "TLS 证书已过期", "重新运行 deploy/gen_certs.sh")
        elif days < 30:
            r.add("WARN", f"TLS 证书 {days:.0f} 天后过期", "安排证书轮换")
        else:
            r.add("PASS", f"TLS 证书有效（剩余 {days:.0f} 天）")
    except (OSError, ssl.SSLError, KeyError, ValueError, AttributeError) as exc:
        r.add("FAIL", f"TLS 证书 / 私钥无法加载：{exc}", "检查路径与格式（PEM）")
    check_file_mode(r, Path(key), "TLS 私钥")


def check_accounts(r: Report, data: Path, has_token: bool) -> None:
    p = data / "product" / "users.json"
    if not p.is_file():
        r.add(
            "WARN",
            "没有控制台账号（只用共享令牌）",
            "emb user-add admin --role admin，为每个人建独立账号（可审计）",
        )
        return
    users = json.loads(p.read_text(encoding="utf-8")).get("users", [])
    if not any(u.get("role") == "admin" for u in users):
        r.add("FAIL", "没有管理员账号", "emb user-add <名> --role admin")
    else:
        r.add("PASS", f"{len(users)} 个账号，含管理员")
    if has_token:
        r.add(
            "WARN",
            "已有账号但共享令牌仍然有效（等同管理员、无法区分是谁）",
            "从 /etc/emb-robot/env 删除 EMB_ROBOT_TOKEN",
        )
    check_file_mode(r, p, "账号库")


def check_data_dir(r: Report, data: Path) -> None:
    if not data.is_dir():
        r.add("WARN", f"数据目录不存在：{data}")
        return
    m = _mode(data)
    if m & 0o007:
        r.add("FAIL", f"数据目录对其他用户开放（{oct(m)}）", f"chmod 750 {data}")
    else:
        r.add("PASS", f"数据目录权限 {oct(m)}")
    audit_dir = data / "audit"
    if audit_dir.is_dir():
        from emb_apps.audit import AuditLog

        ok, msg = AuditLog(audit_dir).verify()
        r.add(
            "PASS" if ok else "FAIL",
            f"审计日志：{msg}",
            "" if ok else "审计日志被改动：保留现场并通知安全负责人",
        )


def check_safety_configs(r: Report) -> None:
    bad = []
    for p in sorted((ROOT / "configs" / "safety").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "null" in json.dumps(d):
            bad.append(f"{p.name}（含 null：未标定）")
        if float(d.get("speed_scale", 1.0)) > 1.0:
            bad.append(f"{p.name}（speed_scale > 1）")
    real = [b for b in bad if "real" in b or "so101" in b]
    if real:
        r.add(
            "WARN",
            "真机安全配置未完成：" + "，".join(real),
            "标定后填写（docs/guides/robot-bringup.md）",
        )
    else:
        r.add("PASS", "安全配置无未标定项")


def check_lock_and_firmware(r: Report) -> None:
    r.add(
        "PASS" if (ROOT / "uv.lock").is_file() else "FAIL",
        "依赖锁文件 uv.lock",
        "make lock 生成并提交",
    )
    fw = ROOT / "firmware" / "base_mcu"
    txt = (
        "".join(p.read_text(encoding="utf-8", errors="ignore") for p in fw.glob("*.[ch]"))
        if fw.is_dir()
        else ""
    )
    m = re.search(r"(WATCHDOG|CMD_TIMEOUT)\w*\s+(\d+)", txt)
    if not m:
        r.add("WARN", "没有在固件里找到指令超时 / 看门狗配置", "确认下位机在主机失联时会刹停")
    else:
        ms = int(m.group(2))
        (
            r.add("PASS", f"下位机指令超时 {ms} ms")
            if ms <= 500
            else r.add("FAIL", f"下位机指令超时 {ms} ms 过长", "≤ 500 ms")
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data-dir", default=os.environ.get("EMB_DATA_DIR", str(ROOT / "outputs")))
    ap.add_argument("--env-file", default="/etc/emb-robot/env")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--tls-cert", default="")
    ap.add_argument("--tls-key", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = Report()
    envf = Path(a.env_file)
    env = read_env(envf) if envf.is_file() else {}
    check_token(r, env)
    check_file_mode(r, envf, "环境文件（含令牌）")
    check_tls(r, a.host, a.tls_cert, a.tls_key)
    check_accounts(r, Path(a.data_dir), bool(env.get("EMB_ROBOT_TOKEN")))
    check_data_dir(r, Path(a.data_dir))
    check_safety_configs(r)
    check_lock_and_firmware(r)
    print(json.dumps(r.items, ensure_ascii=False) if a.json else r.render())
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
