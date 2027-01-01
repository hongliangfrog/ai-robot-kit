"""全屋资产（契约 I8 / I9，系统收敛 P5）：入库的产物合契约、门洞报告是最新的、全屋 MJCF 能加载并稳定步进。
产物由 tools/sync_home_assets.py 从 ai_3d / ai_robots_body 同步生成；这里不需要那两个工程在旁边。"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "sync_home_assets", ROOT / "tools" / "sync_home_assets.py"
)
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)  # type: ignore[union-attr]


def test_assets_match_contracts_and_doorway_report_is_current():
    assert sync.main(["--check"]) == 0


def test_every_room_has_chinese_name_and_objects():
    scene = json.loads(sync.DST_SCENE.read_text(encoding="utf-8"))
    rooms = {r["id"]: r for r in scene["rooms"]}
    assert {"living", "dining", "kitchen", "bedroom_kids", "bedroom_master", "corridor"} <= set(
        rooms
    )
    assert all(r["name_zh"] and r["objects"] > 0 for r in rooms.values())
    furniture = [o for o in scene["objects"] if o["collection"] == "Furniture"]
    assert furniture and all(o["room"] in ("living", "dining", "balcony") for o in furniture)


def test_doorway_check_flags_narrow_doors():
    report = json.loads(sync.DOORWAYS.read_text(encoding="utf-8"))
    need = report["required_width_m"]
    for d in report["doorways"]:
        assert d["passable"] == (d["width_m"] >= need)
    # 卫生间门 0.66 m < 底盘 0.65 m + 两侧各 3 cm：机器人不进卫生间（ADR-0024）
    assert {"Door_Bath_Leaf", "Door_EnSuite_Leaf"} <= set(report["blocked"])


def test_home_mjcf_loads_and_steps():
    import mujoco

    t0 = time.time()
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "scenes" / "home" / "home_humanoid.xml"))
    load_s = time.time() - t0
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    for _ in range(200):
        mujoco.mj_step(m, d)
    assert load_s < 10
    assert all(abs(x) < 1e3 for x in d.qpos), "仿真发散"
