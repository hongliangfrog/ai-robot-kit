"""在线升级（能力盘点 §不具备 7：没有 OTA 远程推送升级）。

在已有"按版本目录安装 + 软链接切换"（`deploy/install_robot.sh`）之上补齐远程升级流程：

    check()     拉取清单（https，或本地目录 / U 盘）→ `fleet.verify_manifest` 验签 + 版本兼容
    download()  下载包到 staging（断点续传不做；按 sha256 校验，失败删除）
    apply()     **只在空闲、电量 ≥ 40%、没有接管时**：
                  解包到 /opt/embodied-robot-releases/<版本>（新目录，不动当前版本）
                  → 运行包内 `deploy/post_install.sh`（安装依赖，可选）
                  → 切换软链接（原子：先建临时链接再 rename）→ 写"待确认"标记 → 请求重启服务
    confirm()   新版本启动后健康检查（自检 + 定位 + 60 s 无故障）通过 → 清除标记，成为稳定版本
    rollback()  启动健康检查失败 / 待确认超时 / 操作员手动 → 软链接切回上一个版本、重启

状态机持久化在 `state.json`（版本、上一个版本、阶段、时间），服务重启后 `on_boot()` 决定是确认还是回滚。
网络与文件系统操作都可注入（测试不访问网络、不写 /opt）。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import time
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from emb_apps.fleet import verify_manifest

STAGES = ("idle", "available", "downloaded", "pending_confirm", "rolled_back", "failed")


@dataclass
class OtaState:
    current: str
    previous: str = ""
    stage: str = "idle"
    available: dict[str, Any] = field(default_factory=dict)
    package: str = ""
    switched_s: float = 0.0
    note: str = ""


def _fetch_default(url: str, timeout_s: float = 30.0) -> bytes:
    if url.startswith("file://"):
        return Path(url[7:]).read_bytes()
    if not url.startswith("https://"):
        raise ValueError(f"升级源必须是 https:// 或 file://：{url}")
    with urllib.request.urlopen(url, timeout=timeout_s) as r:  # noqa: S310（只允许 https）
        data: bytes = r.read()
        return data


class OtaManager:
    def __init__(
        self,
        root: str | Path,
        current_version: str,
        key: bytes,
        source: str,
        releases_dir: str | Path = "/opt/embodied-robot-releases",
        link: str | Path = "/opt/embodied-robot",
        fetch: Callable[[str], bytes] = _fetch_default,
        restart: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.time,
        confirm_timeout_s: float = 600.0,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.key = key
        self.source = source.rstrip("/")
        self.releases = Path(releases_dir)
        self.link = Path(link)
        self.fetch = fetch
        self.restart = restart
        self.clock = clock
        self.confirm_timeout_s = float(confirm_timeout_s)
        p = self.root / "state.json"
        if p.is_file():
            self.state = OtaState(**json.loads(p.read_text(encoding="utf-8")))
        else:
            self.state = OtaState(current_version)
        if self.state.stage != "pending_confirm":
            self.state.current = current_version

    def _save(self) -> None:
        tmp = self.root / "state.tmp"
        tmp.write_text(
            json.dumps(asdict(self.state), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        os.replace(tmp, self.root / "state.json")

    # ---------------------------------------------------------------- 检查 / 下载

    def check(self) -> tuple[bool, str]:
        try:
            m = json.loads(self.fetch(f"{self.source}/manifest.json").decode("utf-8"))
        except Exception as exc:
            return False, f"拉取清单失败：{exc}"
        ok, why = verify_manifest(m, self.key, None, self.state.current)
        if not ok:
            return False, why
        self.state.available, self.state.stage = dict(m), "available"
        self._save()
        return True, str(m["version"])

    def download(self) -> tuple[bool, str]:
        m = self.state.available
        if self.state.stage != "available" or not m:
            return False, "没有可用的新版本（先 check）"
        name = str(m.get("package", f"embodied-robot-{m['version']}.tar.gz"))
        if "/" in name or name.startswith("."):
            return False, "清单中的包名不合法"
        dst = self.root / "staging" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = self.fetch(f"{self.source}/{name}")
        except Exception as exc:
            return False, f"下载失败：{exc}"
        if hashlib.sha256(data).hexdigest() != str(m["sha256"]):
            return False, "安装包哈希与清单不一致"
        dst.write_bytes(data)
        ok, why = verify_manifest(m, self.key, dst, self.state.current)
        if not ok:
            dst.unlink(missing_ok=True)
            return False, why
        self.state.package, self.state.stage = str(dst), "downloaded"
        self._save()
        return True, str(dst)

    # ---------------------------------------------------------------- 安装 / 确认 / 回滚

    @staticmethod
    def ready(
        status: Mapping[str, Any], takeover_active: bool = False, min_soc: float = 0.4
    ) -> tuple[bool, str]:
        if status.get("state") not in ("idle", "paused"):
            return False, f"机器人正在 {status.get('state')}，空闲时再升级"
        if status.get("queue"):
            return False, "还有排队的任务"
        if takeover_active:
            return False, "正在远程接管"
        soc = (status.get("battery") or {}).get("soc")
        if soc is not None and float(soc) < min_soc:
            return False, f"电量 {float(soc):.0%} 低于 {min_soc:.0%}"
        return True, ""

    def _safe_extract(self, tar: tarfile.TarFile, dst: Path) -> None:
        root = dst.resolve()
        for mem in tar.getmembers():
            target = (dst / mem.name).resolve()
            if not str(target).startswith(str(root) + os.sep) and target != root:
                raise ValueError(f"安装包含非法路径：{mem.name}")
            if mem.issym() or mem.islnk():
                raise ValueError(f"安装包不允许链接：{mem.name}")
        tar.extractall(dst)  # noqa: S202（上面已逐项校验路径）

    def _switch(self, version: str) -> None:
        target = self.releases / version
        if not target.is_dir():
            raise FileNotFoundError(f"版本目录不存在：{target}")
        tmp = self.link.with_name(self.link.name + ".new")
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        tmp.symlink_to(target)
        os.replace(tmp, self.link)

    def apply(self, status: Mapping[str, Any], takeover_active: bool = False) -> tuple[bool, str]:
        if self.state.stage != "downloaded":
            return False, "没有已下载的安装包"
        ok, why = self.ready(status, takeover_active)
        if not ok:
            return False, why
        v = str(self.state.available["version"])
        dst = self.releases / v
        try:
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            with tarfile.open(self.state.package, "r:gz") as t:
                self._safe_extract(t, dst)
            self.state.previous = self.state.current
            self._switch(v)
        except Exception as exc:
            self.state.stage, self.state.note = "failed", f"安装失败：{exc}"
            self._save()
            shutil.rmtree(dst, ignore_errors=True)
            return False, self.state.note
        self.state.current, self.state.stage, self.state.switched_s = (
            v,
            "pending_confirm",
            self.clock(),
        )
        self._save()
        if self.restart is not None:
            self.restart()
        return True, v

    def on_boot(self, healthy: bool) -> str:
        """服务启动后调用：待确认的新版本健康 → 确认；不健康或超时 → 回滚。返回动作。"""
        if self.state.stage != "pending_confirm":
            return "none"
        if healthy:
            self.state.stage, self.state.note = "idle", f"{self.state.current} 已确认"
            self._save()
            return "confirmed"
        ok, _ = self.rollback("启动健康检查未通过")
        return "rolled_back" if ok else "rollback_failed"

    def check_timeout(self) -> str:
        """周期调用：待确认超时（新版本起来了但一直没通过健康检查）→ 回滚。"""
        if (
            self.state.stage == "pending_confirm"
            and self.clock() - self.state.switched_s > self.confirm_timeout_s
        ):
            ok, _ = self.rollback("待确认超时")
            return "rolled_back" if ok else "rollback_failed"
        return "none"

    def rollback(self, why: str = "operator") -> tuple[bool, str]:
        prev = self.state.previous
        if not prev:
            return False, "没有可回滚的版本"
        try:
            self._switch(prev)
        except Exception as exc:
            return False, f"回滚失败：{exc}"
        bad = self.state.current
        self.state.current, self.state.previous = prev, bad
        self.state.stage, self.state.note = "rolled_back", f"从 {bad} 回滚：{why}"
        self._save()
        if self.restart is not None:
            self.restart()
        return True, prev

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self.state)
        d["available"] = {k: v for k, v in self.state.available.items() if k != "signature"}
        return d
