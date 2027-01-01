"""操作员网页控制台（产品升级方案 v4 §4.1）：零依赖静态页面，随服务一起发布，`GET /` 返回。

页面只调用公开 HTTP API（`/status`、`/tasks`、`/events/stream`、`/map`、`/places` 等），不绕过服务端校验；
令牌由操作员在页面输入，只存在 `sessionStorage`（关闭标签页即清除）。
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=1)
def console_html() -> bytes:
    return resources.files("emb_apps").joinpath("static/console.html").read_bytes()


@lru_cache(maxsize=1)
def admin_html() -> bytes:
    """管理页（产品待办 P18）：用户、例行任务、区域、隐私、地图变更、中断任务、诊断、OTA。"""
    return resources.files("emb_apps").joinpath("static/admin.html").read_bytes()
