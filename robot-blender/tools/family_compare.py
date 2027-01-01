"""
R48 产品家族对比：读取各变体产物 → WDH1_family.csv + WDH1_family.html

    python3 tools/family_compare.py
默认变体产物在根目录，其余在 variants/<名称>/。
"""
import csv
import html
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import wdh1_variants as V  # noqa: E402

BASE = {"swerve": "四舵轮全向", "diff": "两轮差速 + 万向轮", "mecanum": "四麦克纳姆轮"}
TORSO = {"lift": "升降立柱", "fold": "折叠腿（3 关节）", "fixed": "固定立柱"}
EE = {"hand": "灵巧手（6 主动自由度）", "gripper": "平行夹爪"}


def _dir(name):
    return ROOT if name == V.DEFAULT else os.path.join(ROOT, "variants", name)


def _json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _hits(d):
    try:
        with open(os.path.join(d, "WDH1_interference_report.txt"), encoding="utf-8") as f:
            v = [int(x) for x in re.findall(r"干涉\s+(\d+)\s+对", f.read())]
        return sum(v) if v else None
    except OSError:
        return None


def _dof(d):
    try:
        with open(os.path.join(d, "WDH1_joints.csv"), encoding="utf-8-sig") as f:
            n = 0
            for r in csv.DictReader(f):
                j = r["关节"]
                if re.search(r"_j[12]$|caster_|_grip_b$", j):
                    continue
                n += 1
            return n
    except OSError:
        return None


def collect():
    rows = []
    for name, v in V.VARIANTS.items():
        d = _dir(name)
        s = _json(os.path.join(d, "WDH1_summary.json"))
        c = _json(os.path.join(d, "WDH1_cost.json"))
        size = s.get("bbox_m", {}).get("size", [None] * 3)
        rows.append(dict(
            name=name, title=v["title"][1], base=BASE[v["base"]], torso=TORSO[v["torso"]],
            arm=f"{v['arm_dof']} 自由度 ×2" + (f"（臂长 ×{v['arm_scale']}）"
                                                if v["arm_scale"] != 1 else ""),
            ee=EE[v["ee"]], mass=s.get("total_mass_kg"), size=size,
            parts=s.get("unique_parts"), dof=_dof(d), cost=c.get("total_cny"),
            hits=_hits(d), img=os.path.relpath(os.path.join(d, "WDH1_render.png"), ROOT)
            if os.path.exists(os.path.join(d, "WDH1_render.png")) else None,
            report=os.path.relpath(os.path.join(d, "WDH1_report.html"), ROOT)
            if os.path.exists(os.path.join(d, "WDH1_report.html")) else None,
            built=bool(s)))
    return rows


def main():
    rows = collect()
    with open(os.path.join(ROOT, "WDH1_family.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["变体", "名称", "底盘", "躯干", "手臂", "末端", "质量(kg)", "高度(m)",
                    "主动关节", "物料项", "成本估算(元)", "干涉合计"])
        for r in rows:
            h = r["size"][2]
            w.writerow([r["name"], r["title"], r["base"], r["torso"], r["arm"], r["ee"],
                        r["mass"] or "", f"{h:.3f}" if h else "", r["dof"] or "",
                        r["parts"] or "", r["cost"] or "",
                        "" if r["hits"] is None else r["hits"]])
    cards = []
    for r in rows:
        img = f"<img src='{r['img']}'>" if r["img"] else "<div class='noimg'>未构建</div>"
        link = f"<a href='{r['report']}'>完整报告 →</a>" if r["report"] else ""
        h = r["size"][2]
        cost_s = f"¥{r['cost']:,}" if r["cost"] else "-"
        hit = "" if r["hits"] is None else (
            f"<span class='{'ok' if r['hits'] == 0 else 'bad'}'>干涉 {r['hits']}</span>")
        cards.append(
            f"<div class='card'>{img}<h3>{html.escape(r['title'])}</h3>"
            f"<code>--variant {r['name']}</code><table>"
            f"<tr><td>底盘</td><td>{r['base']}</td></tr>"
            f"<tr><td>躯干</td><td>{r['torso']}</td></tr>"
            f"<tr><td>手臂</td><td>{r['arm']}</td></tr>"
            f"<tr><td>末端</td><td>{r['ee']}</td></tr>"
            f"<tr><td>质量</td><td>{r['mass'] or '-'} kg</td></tr>"
            f"<tr><td>高度</td><td>{f'{h:.2f} m' if h else '-'}</td></tr>"
            f"<tr><td>主动关节</td><td>{r['dof'] or '-'}</td></tr>"
            f"<tr><td>成本估算</td><td>{cost_s}</td></tr>"
            f"</table>{hit} {link}</div>")
    page = ("<!doctype html><html lang='zh'><meta charset='utf-8'><title>WDH-1 产品家族</title>"
            "<style>body{font-family:-apple-system,'PingFang SC','Noto Sans CJK SC',sans-serif;"
            "background:#101216;color:#e6e8eb;margin:0;padding:30px 40px}"
            "h1{margin:0 0 20px}.grid{display:grid;grid-template-columns:repeat(auto-fill,"
            "minmax(330px,1fr));gap:18px}.card{background:#1a1d24;border-radius:12px;"
            "padding:14px}.card img{width:100%;border-radius:8px}.noimg{height:200px;"
            "display:flex;align-items:center;justify-content:center;background:#222;"
            "border-radius:8px;color:#667}h3{margin:10px 0 4px}code{color:#8fb4ff;"
            "font-size:12px}table{width:100%;font-size:13px;margin:8px 0}td{padding:3px 0}"
            "td:first-child{color:#8a93a3;width:80px}a{color:#9ec5ff}.ok{color:#5fd38a}"
            ".bad{color:#ff6b6b}</style><h1>WDH-1 产品家族</h1><div class='grid'>"
            + "".join(cards) + "</div></html>")
    out = os.path.join(ROOT, "WDH1_family.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    built = sum(r["built"] for r in rows)
    print(f"{built}/{len(rows)} 个变体已构建 → {out}")


if __name__ == "__main__":
    main()
