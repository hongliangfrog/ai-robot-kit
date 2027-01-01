#!/usr/bin/env python3
"""语义地图演示：机器人在客餐厅里多次观测物体，融合、处理物体被移动、过期清理（方案 Q6）。

物体位置取自 Blender 场景的真实坐标（assets/scenes/living_room/scene.json）。
"""

from __future__ import annotations

import json

import _path
import numpy as np

from emb_mapping import ObjectMap, evaluate_object_map


def main() -> int:
    scene = json.loads(
        (_path.ROOT / "assets" / "scenes" / "living_room" / "scene.json").read_text(
            encoding="utf-8"
        )
    )
    wanted = {
        "DT_Cup": "cup",
        "Kettle": "kettle",
        "Jar_Green": "jar",
        "Printer": "printer",
        "RedBox": "box",
    }
    gt = [
        (label, obj["center"])
        for obj in scene["objects"]
        for name, label in wanted.items()
        if obj["name"] == name
    ]
    print("真值物体：", [(lbl, np.round(p, 2).tolist()) for lbl, p in gt])

    rng = np.random.default_rng(0)
    m = ObjectMap(association_radius_m=0.2, max_age_s=60.0)
    for t in range(10):  # 10 次巡视，每次带 3 cm 定位噪声，偶尔漏检
        for label, p in gt:
            if rng.random() < 0.8:
                m.observe(
                    label,
                    np.asarray(p) + rng.normal(0, 0.03, 3),
                    float(t),
                    float(rng.uniform(0.6, 0.95)),
                )
    r = evaluate_object_map(m.query(), gt, match_radius_m=0.1)
    print(
        f"\n10 次巡视后：召回率 {r['recall']:.0%}，精确率 {r['precision']:.0%}，平均位置误差 {r['mean_error_m'] * 100:.1f} cm"
    )

    # 杯子被人拿到书桌上：旧位置看不到了（mark_missing），新位置出现新观测
    cup_id = m.query("cup")[0].object_id
    for t in range(10, 14):
        m.visible_candidates(
            lambda p: np.linalg.norm(p[:2] - np.array([2.35, 8.45])) < 0.5, float(t)
        )
        m.observe("cup", np.array([0.4, 3.9, 0.8]) + rng.normal(0, 0.02, 3), float(t), 0.9)
    cups = m.query("cup")
    print(
        f"\n杯子被移动后：地图中 cup 实例 {len(cups)} 个，旧实例还在：{any(c.object_id == cup_id for c in cups)}"
    )
    for c in cups:
        print(
            f"  id={c.object_id} 位置 {np.round(c.position_m, 2)} 置信度 {c.confidence:.2f} 观测 {c.observations} 次"
        )
    removed = m.prune(now_s=100.0)
    print(f"\n100 s 后清理过期物体：删除 {len(removed)} 个，剩余 {len(m)} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
