"""主机资源监控（产品待办 P4）：CPU、内存、磁盘、温度、进程线程存活。

机器人主机（Jetson / NUC）过热降频、内存泄漏、磁盘写满，都会让控制循环变慢直到出事。
`ResourceMonitor.check()` 返回 `HealthIssue` 同构的字典列表，由服务健康监控合并：

- 磁盘剩余 < `disk_warn_mb` → warning 并触发 `on_disk_low`（清理旧日志，`emb_data.retention`）；
  < `disk_crit_mb` → critical（遥测 / 地图写不进去，停止接任务）；
- 内存可用 < `mem_warn_mb` → warning；
- CPU 温度 > `temp_warn_c` → warning；> `temp_crit_c` → critical；
- 1 分钟负载 / 核数 > `load_warn` → warning（控制循环可能超时）；
- 关键线程（worker / health）不存活 → critical（服务内部已死，需要重启）。

只读 `/proc`、`/sys`（Linux），读不到的项跳过；可注入读函数做测试。
"""

from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ResourceConfig:
    disk_warn_mb: float = 2048.0
    disk_crit_mb: float = 300.0
    mem_warn_mb: float = 400.0
    temp_warn_c: float = 80.0
    temp_crit_c: float = 92.0
    load_warn: float = 1.5


def resource_config_from(raw: Any) -> ResourceConfig:
    """由配置 `product.host_resources` 生成阈值；未知字段报错（拼错键名不能静默回落到默认值）。"""
    from dataclasses import fields

    hr = dict(raw or {})
    unknown = set(hr) - {f.name for f in fields(ResourceConfig)}
    if unknown:
        raise ValueError(f"product.host_resources 未知字段：{sorted(unknown)}")
    return ResourceConfig(**{k: float(v) for k, v in hr.items()})


def _mem_available_mb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _max_temp_c() -> float | None:
    temps = []
    for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            temps.append(float(p.read_text().strip()) / 1000.0)
        except (OSError, ValueError):
            continue
    return max(temps) if temps else None


def _load_per_core() -> float | None:
    try:
        return os.getloadavg()[0] / max(1, os.cpu_count() or 1)
    except OSError:
        return None


class ResourceMonitor:
    def __init__(
        self,
        data_dir: str | Path,
        config: ResourceConfig | None = None,
        threads: Sequence[threading.Thread] = (),  # 服务的线程列表（引用）
        on_disk_low: Callable[[], Any] | None = None,
        disk_free_mb: Callable[[Path], float] | None = None,
        mem_mb: Callable[[], float | None] = _mem_available_mb,
        temp_c: Callable[[], float | None] = _max_temp_c,
        load: Callable[[], float | None] = _load_per_core,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config = config or ResourceConfig()
        # 保留引用（不拷贝）：服务 start() 之后才创建的线程也在同一个列表里
        self.threads = threads
        self.on_disk_low = on_disk_low
        self._disk = disk_free_mb or (lambda p: shutil.disk_usage(p).free / 1e6)
        self._mem, self._temp, self._load = mem_mb, temp_c, load
        self.last: dict[str, float | None] = {}

    def check(self) -> list[dict[str, str]]:
        c = self.config
        out: list[dict[str, str]] = []
        disk: float | None = None
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            disk = self._disk(self.data_dir)
        except OSError:
            pass
        mem, temp, load = self._mem(), self._temp(), self._load()
        self.last = {
            "disk_free_mb": disk,
            "mem_available_mb": mem,
            "temp_c": temp,
            "load_per_core": load,
        }
        if disk is not None:
            if disk < c.disk_crit_mb:
                out.append(
                    {"severity": "critical", "source": "host", "message": f"磁盘剩余 {disk:.0f} MB"}
                )
            elif disk < c.disk_warn_mb:
                out.append(
                    {
                        "severity": "warning",
                        "source": "host",
                        "message": f"磁盘剩余 {disk:.0f} MB，正在清理旧日志",
                    }
                )
            if disk < c.disk_warn_mb and self.on_disk_low is not None:
                try:
                    self.on_disk_low()
                except Exception:
                    pass
        if mem is not None and mem < c.mem_warn_mb:
            out.append(
                {"severity": "warning", "source": "host", "message": f"可用内存 {mem:.0f} MB"}
            )
        if temp is not None:
            if temp > c.temp_crit_c:
                out.append(
                    {
                        "severity": "critical",
                        "source": "host",
                        "message": f"主机温度 {temp:.0f}°C 过高",
                    }
                )
            elif temp > c.temp_warn_c:
                out.append(
                    {"severity": "warning", "source": "host", "message": f"主机温度 {temp:.0f}°C"}
                )
        if load is not None and load > c.load_warn:
            out.append(
                {"severity": "warning", "source": "host", "message": f"CPU 负载 {load:.1f}/核"}
            )
        for th in self.threads:
            if not th.is_alive():
                out.append(
                    {
                        "severity": "critical",
                        "source": "host",
                        "message": f"服务线程 {th.name} 已停止",
                    }
                )
        return out
