"""构建信息（迭代 v44）：版本号、提交号、是否有未提交改动。服务启动日志、`/status.build`、诊断包、评测报告用。

- 版本：已安装包 `emb-apps` 的元数据；未安装（源码直接运行）时读环境变量 `EMB_VERSION`，再不行为 `dev`；
- 提交：环境变量 `EMB_GIT_COMMIT`（打包 / 部署时注入）优先；否则在源码树里读 `.git`（只读文件，不调用 git 命令）；
- `dirty`：只有部署时注入 `EMB_GIT_DIRTY=1` 才为 True（读工作区状态需要 git 命令，这里不做）。

所有字段都有兜底值，任何异常都不向外抛（诊断路径上不能因为取版本号而崩溃）。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any


def _pkg_version() -> str:
    """源码里的版本号（emb_core.__version__，发版时与 pyproject 一起改）。

    不读安装元数据：可编辑安装的元数据只在重新安装时更新，v1.3.0 发版后评测记录里仍是 1.2.1。"""
    try:
        from emb_core import __version__

        return str(__version__)
    except Exception:  # 极端情况（emb_core 不可导入）退回安装元数据
        try:
            from importlib.metadata import version

            return version("emb-apps")
        except Exception:
            return os.environ.get("EMB_VERSION", "dev")


def _git_commit(start: Path) -> str:
    env = os.environ.get("EMB_GIT_COMMIT", "").strip()
    if env:
        return env[:12]
    try:
        for d in (start, *start.parents):
            git = d / ".git"
            if git.is_dir():
                head = (git / "HEAD").read_text(encoding="utf-8").strip()
                if head.startswith("ref: "):
                    ref = head[5:]
                    p = git / ref
                    if p.is_file():
                        return p.read_text(encoding="utf-8").strip()[:12]
                    packed = git / "packed-refs"
                    if packed.is_file():
                        for line in packed.read_text(encoding="utf-8").splitlines():
                            if line.endswith(" " + ref):
                                return line.split()[0][:12]
                    return ""
                return head[:12]  # 分离 HEAD
    except OSError:
        return ""
    return ""


@lru_cache(maxsize=1)
def build_info() -> dict[str, Any]:
    return {
        "version": _pkg_version(),
        "commit": _git_commit(Path(__file__).resolve().parent),
        "dirty": os.environ.get("EMB_GIT_DIRTY", "") == "1",
    }
