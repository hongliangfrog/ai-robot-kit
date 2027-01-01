"""
回归对比：比较两次运行产物（summary / 干涉报告 / URDF / BOM），超阈值即报。
纯 Python，不依赖 Blender。

    python3 tools/regress.py baseline/ .           # 对比两个目录
    python3 tools/regress.py --save baseline/      # 把当前产物存为基线
退出码：0 通过，1 有超阈值项（可用于 CI）
"""
import csv
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["WDH1_summary.json", "WDH1_interference_report.txt", "urdf/WDH1.urdf",
         "WDH1_BOM.csv", "WDH1_joints.csv"]

MASS_REL = 0.08       # 总质量相对变化阈值（R4→R5 细化件 +5.8%，属预期）
SUB_REL = 0.15        # 分系统质量相对变化阈值
COG_ABS = 0.02        # 重心变化阈值 m
BBOX_ABS = 0.01       # 外形变化阈值 m


def load(d):
    out = {}
    p = os.path.join(d, "WDH1_summary.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            out["summary"] = json.load(f)
    p = os.path.join(d, "WDH1_interference_report.txt")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            out["hits"] = {m.group(1).strip(): int(m.group(2)) for m in
                           re.finditer(r"^\s+(\S+)\s+干涉\s+(\d+)\s+对", f.read(), re.M)}
    p = os.path.join(d, "urdf", "WDH1.urdf")
    if os.path.exists(p):
        r = ET.parse(p).getroot()
        out["urdf"] = {"links": len(r.findall("link")),
                       "joints": sorted(j.get("name") for j in r.findall("joint"))}
    p = os.path.join(d, "WDH1_BOM.csv")
    if os.path.exists(p):
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        out["bom"] = {r["零件名"]: r for r in rows}
    return out


def compare(a, b):
    issues, notes = [], []
    sa, sb = a.get("summary"), b.get("summary")
    if sa and sb:
        m0, m1 = sa["total_mass_kg"], sb["total_mass_kg"]
        d = (m1 - m0) / m0
        (issues if abs(d) > MASS_REL else notes).append(
            f"总质量 {m0} → {m1} kg ({d:+.1%})")
        for k in sorted(set(sa["subsystem_mass_kg"]) | set(sb["subsystem_mass_kg"])):
            v0, v1 = sa["subsystem_mass_kg"].get(k, 0), sb["subsystem_mass_kg"].get(k, 0)
            rel = (v1 - v0) / v0 if v0 else float("inf")
            if v0 == 0 or v1 == 0:
                notes.append(f"分系统 {k}: {'新增' if v0 == 0 else '移除'} ({v0} → {v1} kg)")
            elif abs(rel) > SUB_REL:
                issues.append(f"分系统 {k}: {v0} → {v1} kg ({rel:+.1%})")
        dc = max(abs(x - y) for x, y in zip(sa["cog_m"], sb["cog_m"]))
        (issues if dc > COG_ABS else notes).append(
            f"重心 {sa['cog_m']} → {sb['cog_m']} (最大偏移 {dc * 1000:.1f} mm)")
        db = max(abs(x - y) for x, y in zip(sa["bbox_m"]["size"], sb["bbox_m"]["size"]))
        (issues if db > BBOX_ABS else notes).append(
            f"外形 {sa['bbox_m']['size']} → {sb['bbox_m']['size']}")
        notes.append(f"物料 {sa['unique_parts']} → {sb['unique_parts']} 项，"
                     f"总数量 {sa['total_qty']} → {sb['total_qty']}")
        if sa["joints_by_type"] != sb["joints_by_type"]:
            notes.append(f"关节 {sa['joints_by_type']} → {sb['joints_by_type']}")
    ha, hb = a.get("hits", {}), b.get("hits", {})
    for k, v in hb.items():
        if v > ha.get(k, 0):
            issues.append(f"干涉 [{k}] {ha.get(k, '-')} → {v} 对")
    if not hb:
        notes.append("新产物没有干涉报告（未运行 --check）")
    ua, ub = a.get("urdf"), b.get("urdf")
    if ua and ub:
        gone = set(ua["joints"]) - set(ub["joints"])
        new = set(ub["joints"]) - set(ua["joints"])
        if gone:
            issues.append(f"URDF 丢失关节: {sorted(gone)}")
        if new:
            notes.append(f"URDF 新增关节: {sorted(new)}")
        notes.append(f"URDF 连杆 {ua['links']} → {ub['links']}")
    ba, bb = a.get("bom", {}), b.get("bom", {})
    if ba and bb:
        gone = sorted(set(ba) - set(bb))
        if gone:
            issues.append(f"BOM 删除 {len(gone)} 项: {gone[:10]}{' ...' if len(gone) > 10 else ''}")
        new = sorted(set(bb) - set(ba))
        if new:
            notes.append(f"BOM 新增 {len(new)} 项")
    return issues, notes


def save(dst):
    for f in FILES:
        s = os.path.join(HERE, f)
        if os.path.exists(s):
            os.makedirs(os.path.dirname(os.path.join(dst, f)) or dst, exist_ok=True)
            shutil.copy2(s, os.path.join(dst, f))
    print(f"基线已保存到 {dst}")


def main(argv):
    if len(argv) >= 2 and argv[0] == "--save":
        save(argv[1])
        return 0
    if len(argv) != 2:
        print(__doc__)
        return 2
    issues, notes = compare(load(argv[0]), load(argv[1]))
    for n in notes:
        print("  ·", n)
    for i in issues:
        print("  ✗", i)
    print("回归通过" if not issues else f"回归失败：{len(issues)} 项超阈值")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
