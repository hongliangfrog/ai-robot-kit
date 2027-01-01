"""隐私（产品待办 P7）：隐私模式、隐私区、个人数据导出与删除。

家用机器人带摄像头走来走去，用户最关心"它拍了什么、存在哪、能不能删"。

- **隐私模式**（`PrivacyGuard.mode`）：`normal` / `no_images`（不保存任何图像，感知照常在内存中工作）/
  `paused_camera`（相机不采集：只能执行不需要视觉的任务，例如去某个地点）；
- **隐私区**（`emb_mapping.zones` 的 `privacy`）：机器人在区内时等同 `no_images`；
- `allow_image_storage(xy)`：飞行记录器、示教录制、诊断包在保存图像前都调用它；
- `export_personal_data(dir)`：打包本机保存的与用户相关的数据（遥测、任务历史、长期记忆、账号列表不含口令）；
- `delete_personal_data(...)`：删除上述数据（保留地图与标定，保证机器人还能用），写审计记录。

模式持久化 JSON；切换写事件（控制台显示当前隐私状态图标）。
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

MODES = ("normal", "no_images", "paused_camera")
PERSONAL = (
    "robot_logs",
    "flight_records",
    "memory",
    "data_engine",
    "diagnostics",
    "upload_queue",
    "product/checkpoint.json",
)


class PrivacyGuard:
    def __init__(
        self,
        path: str | Path | None = None,
        zones: Any = None,
        on_change: Callable[[str], None] | None = None,
    ) -> None:
        self.path = Path(path) if path else None
        self.zones = zones
        self.on_change = on_change
        self.mode = "normal"
        if self.path is not None and self.path.is_file():
            try:
                m = json.loads(self.path.read_text(encoding="utf-8")).get("mode", "normal")
                self.mode = m if m in MODES else "normal"
            except (OSError, json.JSONDecodeError):
                pass

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"隐私模式应为 {MODES}")
        self.mode = mode
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"mode": mode, "t": time.time()}), encoding="utf-8")
            os.replace(tmp, self.path)
        if self.on_change is not None:
            self.on_change(mode)

    def camera_enabled(self) -> bool:
        return self.mode != "paused_camera"

    def allow_image_storage(self, xy: tuple[float, float] | None = None) -> bool:
        if self.mode != "normal":
            return False
        if xy is not None and self.zones is not None and self.zones.privacy(*xy):
            return False
        return True


def export_personal_data(
    data_dir: str | Path, out_zip: str | Path, include_images: bool = False
) -> Path:
    d = Path(data_dir)
    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = set() if include_images else {".npz", ".png", ".jpg", ".jpeg"}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in PERSONAL:
            p = d / rel
            files = [p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []
            for f in files:
                if f.is_file() and f.suffix.lower() not in skip:
                    z.write(f, str(f.relative_to(d)))
        users = d / "product" / "users.json"
        if users.is_file():
            names = [
                {"name": u.get("name"), "role": u.get("role")}
                for u in json.loads(users.read_text(encoding="utf-8")).get("users", [])
            ]
            z.writestr("product/users.json", json.dumps(names, ensure_ascii=False, indent=1))
    return out


def delete_personal_data(
    data_dir: str | Path, audit: Callable[[dict[str, Any]], None] | None = None
) -> list[str]:
    """删除个人数据（不删地图、标定、账号、配置）。返回删除的路径。"""
    d = Path(data_dir).resolve()
    removed = []
    for rel in PERSONAL:
        p = (d / rel).resolve()
        if d not in p.parents:
            continue
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(str(p))
        elif p.is_file():
            p.unlink(missing_ok=True)
            removed.append(str(p))
    if audit is not None:
        audit({"event": "personal_data_deleted", "paths": removed, "t": round(time.time(), 3)})
    return removed
