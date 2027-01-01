"""一键导出诊断包（能力盘点 §不具备 7：没有一键导出诊断包、自动上传故障片段）。

`export(service, out_dir)` 收集：
- 版本、配置摘要（去掉令牌 / 密钥类字段）、状态快照、最近事件、健康问题、SLO；
- 最近 N 份遥测日志尾部、最近 N 条飞行记录（**默认不含图像**）；
- 指标文本（Prometheus）、最近追踪（span 树）；
打包成 zip（复用 `fleet.build_diagnostic_bundle`，有大小上限）。

`AutoUploader`：故障 / 失败时自动生成诊断包，放进上传队列目录；实际上传由部署方的
同步进程（`tools/sync_cloud.py`，https + 设备证书）完成，本模块**不发起网络请求**。
只有配置 `auto_upload: true` 且用户同意（`consent: true`）时才启用。
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from emb_apps.fleet import build_diagnostic_bundle

_SECRET = re.compile(r"(token|secret|password|passwd|key|credential)", re.IGNORECASE)


def redact(d: Any) -> Any:
    if isinstance(d, Mapping):
        return {k: ("***" if _SECRET.search(str(k)) else redact(v)) for k, v in d.items()}
    if isinstance(d, list | tuple):
        return [redact(v) for v in d]
    return d


def _recent(dirpath: Path, pattern: str, n: int) -> list[Path]:
    if not dirpath.is_dir():
        return []
    return sorted(dirpath.glob(pattern), key=lambda p: p.stat().st_mtime)[-n:]


def export(
    service: Any,
    out_dir: str | Path,
    data_dir: str | Path,
    version: str = "",
    config: Mapping[str, Any] | None = None,
    include_images: bool = False,
    n_logs: int = 3,
    n_records: int = 5,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(data_dir)
    staging = out / f"diag_{time.strftime('%Y%m%d_%H%M%S')}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        status = service.status()
    except Exception as exc:
        status = {"error": str(exc)}
    (staging / "status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=1, default=str), "utf-8"
    )
    (staging / "events.json").write_text(
        json.dumps(list(getattr(service, "events", []))[-300:], ensure_ascii=False, default=str),
        "utf-8",
    )
    if config is not None:
        (staging / "config.json").write_text(
            json.dumps(redact(config), ensure_ascii=False, indent=1, default=str), "utf-8"
        )
    # 迭代 v36：装配清单独立成文件（与评测输出同格式，可直接 manifest_diff），另附指纹 / 漂移 / 监督状态
    manifest = getattr(service, "assembly_manifest", None)
    if manifest:
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8"
        )
        st = status if isinstance(status, dict) else {}
        (staging / "assembly.json").write_text(
            json.dumps(
                {
                    "fingerprint": st.get(
                        "assembly_fingerprint", getattr(service, "assembly_fingerprint", "")
                    ),
                    "drift": st.get("assembly_drift"),
                    "supervisor": st.get("supervisor"),
                },
                ensure_ascii=False,
                indent=1,
                default=str,
            ),
            "utf-8",
        )
    try:
        from emb_core.metrics import REGISTRY
        from emb_core.tracing import TRACER

        (staging / "metrics.txt").write_text(REGISTRY.render(), "utf-8")
        (staging / "traces.json").write_text(
            json.dumps([s.to_dict() for s in TRACER.recent(20)], ensure_ascii=False, default=str),
            "utf-8",
        )
    except Exception:
        pass
    # 遥测只取尾部（每份最多 2000 行）
    for p in _recent(data / "robot_logs", "*.jsonl", n_logs):
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[-2000:]
        (staging / f"log_{p.name}").write_text("\n".join(lines), "utf-8")
    latest = data / "startup" / "latest.json"  # 迭代 v47：最近一次启动报告
    if latest.is_file():
        (staging / "startup_latest.json").write_text(latest.read_text(encoding="utf-8"), "utf-8")
    files: list[Path] = [staging]
    files += _recent(data / "flight_records", "*", n_records)
    meta = {
        "version": version,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "include_images": include_images,
    }
    z = build_diagnostic_bundle(
        out / f"{staging.name}.zip", files, meta, include_images=include_images
    )
    for f in staging.iterdir():
        f.unlink()
    staging.rmdir()
    return z


class AutoUploader:
    """故障时自动生成诊断包放进上传队列（需要用户同意）。同一错误码 1 小时内只打一次包。"""

    def __init__(
        self,
        service: Any,
        queue_dir: str | Path,
        data_dir: str | Path,
        consent: bool,
        version: str = "",
        cooldown_s: float = 3600.0,
    ) -> None:
        self.service = service
        self.queue_dir = Path(queue_dir)
        self.data_dir = Path(data_dir)
        self.consent = bool(consent)
        self.version = version
        self.cooldown_s = float(cooldown_s)
        self._last: dict[str, float] = {}
        self.bundles: list[Path] = []

    def on_service_event(self, ev: Mapping[str, Any]) -> Path | None:
        if not self.consent:
            return None
        if not (ev.get("kind") == "state" and ev.get("new") == "fault"):
            return None
        from emb_apps.explain import explain

        code = explain(str(ev.get("reason", ""))).code
        now = time.monotonic()
        if now - self._last.get(code, -1e18) < self.cooldown_s:
            return None
        self._last[code] = now
        try:
            z = export(self.service, self.queue_dir, self.data_dir, self.version)
        except Exception:
            return None
        self.bundles.append(z)
        return z
