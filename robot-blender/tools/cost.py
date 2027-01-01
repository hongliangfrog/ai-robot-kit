"""
R35 BOM 成本估算（量级估算 ±40%，用于看成本结构，不能用于报价）。

    python3 tools/cost.py [产物目录]  → WDH1_cost.csv、WDH1_cost.json
规则优先级：零件名 / 规格关键词 > 关节模组型号 > 类别 + 材料按 kg 计价。
"""
import csv
import json
import os
import re
import sys

# 关节模组整模组价（元，含电机 / 谐波 / 编码器 / 制动 / 驱动，按量产 1k 台估）
ACT_PRICE = {"WJ-130": 9800, "WJ-100": 6800, "WJ-80": 4800, "WJ-60": 3200, "WJ-50": 2200}
# (正则, 单价 元/件)
PART_PRICE = [
    (r"compute_module$", 14000), (r"lidar_\*_body$", 9000), (r"battery_cells$", 18),
    (r"battery_bms_pcb$", 1500), (r"(base_depth_cam|chest_cam|depth_cam)$", 1600),
    (r"stereo_cam_bar$", 2200), (r"_wrist_cam$", 450), (r"_ft_ring$", 5500),
    (r"_linear_actuators$", 900), (r"safety_plc$", 4200), (r"safety_relays$", 380),
    (r"main_contactor$", 650), (r"dcdc_module$", 1200), (r"lift_motor$", 1800),
    (r"lift_ballscrew$", 600), (r"lift_rails$", 480), (r"_steer_motor$", 1500),
    (r"_hub_stator$", 1400), (r"hmi_touchscreen$", 900), (r"net_5g_module$", 1100),
    (r"imu$", 800), (r"gnss_antenna$", 1200), (r"wireless_estop_receiver$", 900),
    (r"face_oled$", 260), (r"_tactile_fpc$", 180), (r"chassis_controller$", 1500),
    (r"pdu_board$", 600), (r"head_compute_pcb$", 2600), (r"_steer_bearings$", 90),
    (r"_wheel_brake$", 260), (r"_wheel_enc_head$", 120), (r"_tire$", 180),
    (r"estop", 120), (r"_limit_switches$", 60), (r"_home_sensor$", 60),
]
# 按 kg 计价（元/kg，含加工）：(类别, 材料键前缀)
KG_PRICE = [
    ("自制 MAKE", "alu", 180), ("自制 MAKE", "steel", 90), ("自制 MAKE", "carbon", 900),
    ("自制 MAKE", "shell", 220), ("自制 MAKE", "black", 120), ("自制 MAKE", "", 150),
    ("外购 BUY", "", 400), ("PCBA", "", 3000), ("线束 HARNESS", "", 600),
    ("标准件 STD", "", 60), ("标签 LABEL", "", 50),
]


def unit_price(row):
    n, cat, mat = row["零件名"], row["类别"], row["材料键"]
    qty = max(1, int(row["数量"]))
    kg = float(row["单件质量(g)"]) / 1000
    for rx, p in PART_PRICE:
        if re.search(rx, n):
            return p, "件价"
    m = re.match(r"^(WJ-\d+)_", n)
    if m:
        return None, m.group(1)       # 模组内零件：由整模组价统一计
    for c, mk, p in KG_PRICE:
        if cat == c and mat.startswith(mk):
            return max(2.0, kg * p), "kg"
    return max(2.0, kg * 150), "kg"
    _ = qty


def estimate(d):
    with open(os.path.join(d, "WDH1_BOM.csv"), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    items, by_sub = [], {}
    for r in rows:
        up, basis = unit_price(r)
        if up is None:
            continue
        tot = up * int(r["数量"])
        items.append((r["物料编码"], r["子系统"], r["零件名"], r["类别"], int(r["数量"]),
                      up, tot, basis))
        by_sub[r["子系统"]] = by_sub.get(r["子系统"], 0) + tot
    p = os.path.join(d, "WDH1_actuators.csv")
    if os.path.exists(p):
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                n = int(r["用量"])
                if n:
                    up = ACT_PRICE.get(r["型号"], 3000)
                    items.append(("-", "ACT", f"{r['型号']} 一体化关节模组", "外购 BUY", n, up,
                                  up * n, "模组价"))
                    by_sub["ACT"] = by_sub.get("ACT", 0) + up * n
    items.sort(key=lambda x: -x[6])
    total = sum(x[6] for x in items)
    with open(os.path.join(d, "WDH1_cost.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["物料编码", "子系统", "零件名", "类别", "数量", "单价(元)", "合计(元)",
                    "计价依据"])
        for x in items:
            w.writerow(list(x[:5]) + [f"{x[5]:.0f}", f"{x[6]:.0f}", x[7]])
        w.writerow([])
        w.writerow(["", "", "整机 BOM 成本估算", "", "", "", f"{total:.0f}", "±40%"])
    data = {"total_cny": round(total), "by_subsystem": {k: round(v) for k, v in
                                                        sorted(by_sub.items(),
                                                               key=lambda x: -x[1])},
            "top": [{"name": x[2], "qty": x[4], "total": round(x[6])} for x in items[:20]],
            "note": "量级估算 ±40%，按 1k 台量产价，不含组装 / 测试 / 认证 / 利润"}
    with open(os.path.join(d, "WDH1_cost.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return data


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    r = estimate(d)
    print(f"整机 BOM 成本估算 ¥{r['total_cny']:,}（±40%）")
    for k, v in r["by_subsystem"].items():
        print(f"  {k:4s} ¥{v:>9,}  {v / r['total_cny']:.0%}")
