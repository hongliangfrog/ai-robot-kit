"""仓库级 pytest 配置（docs/history/integration-readiness-todo.md P3-3）。

给启动 MuJoCo 的测试自动打 `sim` 标记，配合 Makefile 的分层目标：
- `make test-fast`：`-m "not sim and not hil and not gpu"`，秒级，CI 第一阶段；
- `make test-sim`：`-m sim`，需要 MuJoCo，CI 第二阶段。

判据是路径而不是内容：这些文件 / 目录里的测试都会创建 `MjModel` 或经 `build_session` 连接仿真机器人，
逐条检测内容既不可靠也没必要。新增会启动 MuJoCo 的测试文件时，把路径加进 `_SIM_PATH_PARTS`。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_SIM_PATH_PARTS = (
    "packages/emb_hal/tests/test_hal_mujoco.py",
    "packages/emb_hal/tests/test_hal_mujoco_mobile.py",
    "packages/emb_eval/tests/test_eval_pick_place.py",
    "packages/emb_apps/tests/test_apps_cli.py",
    "packages/emb_apps/tests/test_apps_building.py",
    "packages/emb_apps/tests/test_apps_integration_round3.py",
    "tests/tools/test_tools_build_mjcf.py",  # 只有这个文件要 MuJoCo；tests/tools 下其余测试是快速测试
    "tests/integration/",
)


def pytest_collection_modifyitems(config: Any, items: list[Any]) -> None:
    import pytest

    root = Path(str(config.rootpath))
    for item in items:
        try:
            rel = Path(str(item.fspath)).resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        if any(part in rel for part in _SIM_PATH_PARTS):
            item.add_marker(pytest.mark.sim)
