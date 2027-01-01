"""
R12 评审报告页：把各产物汇总成单页 HTML（纯标准库，图片用相对路径）。

    python3 tools/make_report.py [产物目录]      → WDH1_report.html
build_robot.py 在 --all / --report 时自动调用 build(out_dir)。
"""
import csv
import html
import json
import os
import re
import sys

IMAGES = [  # 文件, 标题
    ("WDH1_render.png", "主图"),
    ("WDH1_shot_hero.png", "低机位"), ("WDH1_shot_overview.png", "俯瞰"),
    ("WDH1_shot_hand.png", "灵巧手"), ("WDH1_shot_head.png", "头部"),
    ("WDH1_shot_swerve.png", "舵轮"), ("WDH1_shot_back.png", "背部服务面"),
    ("WDH1_cutaway_WJ-100.png", "WJ-100 关节剖切"),
    ("WDH1_exploded_WJ-100.png", "WJ-100 轴向爆炸"),
    ("WDH1_view_section.png", "XZ 中面剖视"),
    ("WDH1_view_front.png", "前视"), ("WDH1_view_side.png", "侧视"),
    ("WDH1_view_top.png", "顶视"),
    ("WDH1_poster.png", "规格海报"), ("WDH1_callouts.png", "部件标注"),
    ("WDH1_dims_front.png", "尺寸 前视"), ("WDH1_dims_side.png", "尺寸 侧视"),
    ("WDH1_workspace.png", "手臂工作空间"), ("WDH1_systems.png", "子系统着色"),
    ("WDH1_harness.png", "线束走向"), ("WDH1_stability.png", "重心稳定性"),
    ("WDH1_xray.png", "X 光透视"), ("WDH1_explode_all.png", "整机爆炸图"),
    ("WDH1_night.png", "夜间灯效"), ("WDH1_liveries.png", "涂装方案"),
    ("WDH1_storyboard.png", "任务故事板"),
    ("WDH1_scale.png", "人体比例"), ("WDH1_fleet.png", "机队"),
    ("WDH1_thermal.png", "热分布示意"), ("WDH1_assembly.png", "装配序列"),
    ("WDH1_macro_harmonic.png", "微距 谐波齿圈"), ("WDH1_macro_tactile.png", "微距 触觉阵列"),
    ("WDH1_macro_slewing.png", "微距 回转支承"), ("WDH1_compare.png", "R4 基线 vs 当前"),
]

CSS = """
body{font-family:-apple-system,"PingFang SC","Noto Sans CJK SC",sans-serif;margin:0;
background:#101216;color:#e6e8eb}
header{padding:28px 40px;background:#181b21;border-bottom:1px solid #2a2e36}
h1{margin:0;font-size:26px}h2{font-size:18px;margin:36px 0 12px;color:#9ec5ff}
main{padding:0 40px 60px;max-width:1500px}
.cards{display:flex;flex-wrap:wrap;gap:14px;margin-top:18px}
.card{background:#1d2129;border-radius:10px;padding:14px 18px;min-width:150px}
.card b{display:block;font-size:22px;margin-top:4px}
.card span{color:#8a93a3;font-size:12px}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}
figure{margin:0;background:#1d2129;border-radius:10px;overflow:hidden}
figure img{width:100%;display:block}figcaption{padding:8px 12px;font-size:13px;color:#aab}
table{border-collapse:collapse;width:100%;font-size:13px;background:#171a20}
th,td{border-bottom:1px solid #2a2e36;padding:6px 10px;text-align:left}
th{background:#1f232b;color:#9ec5ff;position:sticky;top:0}
.bar{height:10px;background:linear-gradient(90deg,#3d7bff,#6fd3ff);border-radius:5px}
.ok{color:#5fd38a}.bad{color:#ff6b6b}.warn{color:#ffc857}
pre{background:#171a20;padding:12px;border-radius:8px;overflow:auto;font-size:12px}
.scroll{max-height:460px;overflow:auto}
.hero{width:100%;max-height:560px;object-fit:cover;border-radius:12px;margin-top:22px}
nav{position:sticky;top:0;background:#101216ee;padding:10px 0;z-index:5;
border-bottom:1px solid #2a2e36}
nav a{color:#9ec5ff;margin-right:16px;font-size:13px;text-decoration:none}
.lb{display:none;position:fixed;inset:0;background:#000d;z-index:9;
align-items:center;justify-content:center}
.lb:target{display:flex}.lb img{max-width:94vw;max-height:92vh;border-radius:6px}
.pie{width:220px;height:220px;border-radius:50%;flex:none}
.pierow{display:flex;gap:30px;align-items:center;flex-wrap:wrap}
.dot{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
"""
PIE_COL = ["#3d7bff", "#ff7a1a", "#5fd38a", "#ffc857", "#b36bff", "#2ed3d3", "#ff5c8a",
           "#8a93a3", "#e6e8eb", "#6f8f3d"]


def _read(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8-sig") as f:
        return f.read()


def _csv(d, name):
    t = _read(d, name)
    return list(csv.reader(t.splitlines())) if t else []


def _table(rows, cols=None, limit=None):
    if not rows:
        return "<p>（无数据）</p>"
    head, body = rows[0], rows[1:]
    idx = [head.index(c) for c in cols if c in head] if cols else range(len(head))
    out = ["<div class='scroll'><table><tr>"]
    out += [f"<th>{html.escape(head[i])}</th>" for i in idx]
    out.append("</tr>")
    for r in body[:limit]:
        out.append("<tr>" + "".join(f"<td>{html.escape(r[i]) if i < len(r) else ''}</td>"
                                    for i in idx) + "</tr>")
    out.append("</table></div>")
    return "".join(out)


def build(d):
    if os.path.exists(os.path.join(d, "WDH1_BOM.csv")):     # R35：先刷新成本估算
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import cost
            cost.estimate(d)
        except Exception as e:     # noqa: BLE001
            print(f"[WDH-1] 成本估算跳过: {e}")
    s = json.loads(_read(d, "WDH1_summary.json") or "{}")
    parts = [f"<!doctype html><html lang='zh'><meta charset='utf-8'>"
             f"<title>WDH-1 评审报告</title><style>{CSS}</style><body><header>"
             f"<h1>{html.escape(s.get('model', 'WDH-1'))} 评审报告</h1>"
             f"<div style='color:#8a93a3;margin-top:6px'>生成 {s.get('generated', '-')}"
             f" · Blender {s.get('blender', '-')}</div><div class='cards'>"]
    jt = s.get("joints_by_type", {})
    size = s.get("bbox_m", {}).get("size", [0, 0, 0])
    for k, v in (("整机质量", f"{s.get('total_mass_kg', '-')} kg"),
                 ("重心高度", f"{s.get('cog_m', [0, 0, 0])[2]:.3f} m"),
                 ("外形 L×W×H", "×".join(f"{x:.2f}" for x in size) + " m"),
                 ("物料 / 数量", f"{s.get('unique_parts', '-')} / {s.get('total_qty', '-')}"),
                 ("关节", f"{sum(jt.values())}"),
                 ("零件物体", f"{s.get('total_part_objects', '-')}")):
        parts.append(f"<div class='card'><span>{k}</span><b>{v}</b></div>")
    parts.append("</div>")      # 关闭 cards
    if os.path.exists(os.path.join(d, "WDH1_render.png")):
        parts.append("<img class='hero' src='WDH1_render.png'>")
    parts.append("</header><main><nav>" + "".join(
        f"<a href='#{a}'>{t}</a>" for a, t in (
            ("g", "图库"), ("m", "质量"), ("c", "成本"), ("q", "验证"), ("j", "关节"),
            ("b", "BOM"))) + "</nav>")

    imgs = [(f, t) for f, t in IMAGES if os.path.exists(os.path.join(d, f))]
    if imgs:
        parts.append("<h2 id='g'>图库</h2><div class='gallery'>")
        for i, (f, t) in enumerate(imgs):
            parts.append(f"<figure><a href='#lb{i}'><img src='{f}' loading='lazy'></a>"
                         f"<figcaption>{t}</figcaption></figure>")
        parts.append("</div>")
        parts += [f"<a class='lb' id='lb{i}' href='#g'><img src='{f}'></a>"
                  for i, (f, _) in enumerate(imgs)]

    sub = s.get("subsystem_mass_kg", {})
    if sub:
        mx = max(sub.values())
        parts.append("<h2 id='m'>分系统质量</h2><table>")
        for k, v in sorted(sub.items(), key=lambda x: -x[1]):
            parts.append(f"<tr><td style='width:200px'>{html.escape(k)}</td>"
                         f"<td style='width:90px'>{v:.2f} kg</td><td><div class='bar' "
                         f"style='width:{v / mx * 100:.0f}%'></div></td></tr>")
        parts.append("</table>")

    cost = _read(d, "WDH1_cost.json")
    if cost:
        c = json.loads(cost)
        tot = max(c["total_cny"], 1)
        acc, seg, leg = 0.0, [], []
        for i, (k, v) in enumerate(c["by_subsystem"].items()):
            col = PIE_COL[i % len(PIE_COL)]
            a0, acc = acc, acc + v / tot * 100
            seg.append(f"{col} {a0:.2f}% {acc:.2f}%")
            leg.append(f"<div><span class='dot' style='background:{col}'></span>"
                       f"{html.escape(k)}  ¥{v:,}  ({v / tot:.0%})</div>")
        parts.append(f"<h2 id='c'>BOM 成本估算 ¥{c['total_cny']:,}</h2><div class='pierow'>"
                     f"<div class='pie' style='background:conic-gradient({','.join(seg)})'>"
                     f"</div><div>{''.join(leg)}</div></div>"
                     f"<p style='color:#8a93a3'>{html.escape(c.get('note', ''))}</p>")
    rep = _read(d, "WDH1_interference_report.txt")
    if rep:
        rows = re.findall(r"^\s+(\S+)\s+干涉\s+(\d+)\s+对", rep, re.M)
        parts.append("<h2 id='q'>多姿态干涉</h2><table><tr><th>姿态</th><th>干涉对数</th></tr>")
        for n, c in rows:
            cls = "ok" if c == "0" else "bad"
            parts.append(f"<tr><td>{n}</td><td class='{cls}'>{c}</td></tr>")
        parts.append("</table>")
    mo = _read(d, "WDH1_motion_report.txt")
    if mo:
        m = re.search(r"累计干涉\s*(\d+)", mo)
        c = m.group(1) if m else "?"
        parts.append(f"<h2>动作演示动态干涉</h2><p class='{'ok' if c == '0' else 'warn'}'>"
                     f"取货架 + 搬箱子，累计 {c} 对（详见 WDH1_motion_report.txt）</p>")
    for fn, title in (("WDH1_urdf_check.txt", "URDF / MuJoCo 校验与静力矩"),
                      ("WDH1_r5_audit.txt", "R5 审计（同连杆穿透 / 硬限位）")):
        t = _read(d, fn)
        if t:
            parts.append(f"<h2>{title}</h2><pre>{html.escape(t)}</pre>")

    for fn, title in (("WDH1_stability.csv", "静稳定性（每手 +3 kg）"),
                      ("WDH1_workspace.csv", "手臂工作空间统计")):
        rows = _csv(d, fn)
        if rows:
            parts.append(f"<h2>{title}</h2>" + _table(rows))
    st = _read(d, "WDH1_showcase_status.json")
    if st:
        parts.append("<h2>展示图生成状态</h2><table><tr><th>项</th><th>结果</th><th>耗时 s</th>"
                     "<th>说明</th></tr>")
        for k, v in json.loads(st).items():
            ok = v.get("ok")
            parts.append(f"<tr><td>{html.escape(v.get('desc', k))}</td>"
                         f"<td class='{'ok' if ok else 'bad'}'>{'成功' if ok else '失败'}</td>"
                         f"<td>{v.get('sec', '')}</td>"
                         f"<td>{html.escape(v.get('error', '') if not ok else '')}</td></tr>")
        parts.append("</table>")
    for fn, label in (("WDH1_viewer.html", "网页 3D 查看器"), ("WDH1_film.mp4", "开机短片"),
                      ("WDH1_turntable.mp4", "转台动画")):
        if os.path.exists(os.path.join(d, fn)):
            parts.append(f"<p><a style='color:#9ec5ff' href='{fn}'>▶ {label}</a></p>")
    parts.append("<h2 id='j'>关节模组型号</h2>" + _table(_csv(d, "WDH1_actuators.csv")))
    parts.append("<h2>关节规格</h2>" + _table(
        _csv(d, "WDH1_joints.csv"),
        ["关节", "类型", "轴(局部)", "下限", "上限", "额定力矩/推力", "最大速度", "父连杆"]))

    bom = _csv(d, "WDH1_BOM.csv")
    if bom:
        h = bom[0]
        ci, qi, mi = h.index("类别"), h.index("数量"), h.index("合计质量(g)")
        cat = {}
        for r in bom[1:]:
            a = cat.setdefault(r[ci], [0, 0, 0.0])
            a[0] += 1
            a[1] += int(r[qi])
            a[2] += float(r[mi])
        parts.append("<h2 id='b'>BOM 类别统计</h2><table><tr><th>类别</th><th>物料项</th>"
                     "<th>数量</th><th>质量 kg</th></tr>")
        for k, (n, q, m) in sorted(cat.items(), key=lambda x: -x[1][2]):
            parts.append(f"<tr><td>{k}</td><td>{n}</td><td>{q}</td><td>{m / 1000:.2f}</td></tr>")
        parts.append("</table>")
        top = [h] + sorted(bom[1:], key=lambda r: -float(r[mi]))
        parts.append("<h2>质量前 25 零件</h2>" + _table(
            top, ["物料编码", "零件名", "类别", "数量", "规格", "牌号", "合计质量(g)"], 25))
    parts.append("<p style='color:#667;margin-top:40px'>质量为 网格体积 × 密度 估算，"
                 "误差约 ±20%；量产需在参数化 CAD 中重建。</p></main></body></html>")
    out = os.path.join(d, "WDH1_report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return out


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    print(build(d))
