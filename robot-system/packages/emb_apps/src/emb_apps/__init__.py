"""emb_apps：L5 应用层。命令行入口 `emb`，只做组装，不含业务逻辑。"""

from __future__ import annotations

from emb_apps.build import Session, build_session

__all__ = ["Session", "build_session"]
