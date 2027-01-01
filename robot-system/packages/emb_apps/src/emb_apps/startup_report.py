"""启动报告（迭代 v47）：每次服务启动写一份 JSON，回答"这次启动的是什么、成功了没有"。

`<数据目录>/startup/<时间戳>.json` + `latest.json`（覆盖）。内容：构建信息、实验名、profile、装配指纹、装配清单、
开机结果（自检 + 重定位）。只保留最近 `keep` 份。敏感信息不进报告（清单与构建信息本身不含密钥）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from emb_apps.build_info import build_info


def write_startup_report(
    data_dir: Path, asm: Any, boot_ok: bool, experiment: str = "", keep: int = 20
) -> Path:
    d = Path(data_dir) / "startup"
    d.mkdir(parents=True, exist_ok=True)
    rep = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "build": build_info(),
        "experiment": experiment,
        "profile": getattr(asm, "profile", ""),
        "assembly_fingerprint": asm.fingerprint(),
        "boot_ok": bool(boot_ok),
        "fault": getattr(getattr(asm, "service", None), "fault_reason", ""),
        "manifest": asm.manifest(),
    }
    text = json.dumps(rep, ensure_ascii=False, indent=1, default=str)
    path = d / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(text, encoding="utf-8")
    (d / "latest.json").write_text(text, encoding="utf-8")
    old = sorted((p for p in d.glob("*.json") if p.name != "latest.json"), key=lambda p: p.name)
    for p in old[:-keep] if keep > 0 else []:
        p.unlink(missing_ok=True)
    return path
