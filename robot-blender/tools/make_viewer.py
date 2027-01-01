"""
R29 网页 3D 查看器：WDH1.glb + WDH1_hotspots.json → WDH1_viewer.html

    python3 tools/make_viewer.py [产物目录]
    python3 -m http.server   # 在产物目录下启动，再打开 http://localhost:8000/WDH1_viewer.html
（浏览器禁止 file:// 加载 GLB；model-viewer 3.5.0 从 Google CDN 加载，需要联网）
"""
import html
import json
import os
import sys

MV = "https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0/model-viewer.min.js"

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>WDH-1 3D</title>
<script type="module" src="{mv}"></script>
<style>
html,body{{margin:0;height:100%;background:#0d0f13;color:#e8eaed;
font-family:-apple-system,"PingFang SC","Noto Sans CJK SC",sans-serif}}
model-viewer{{width:100%;height:100%;--poster-color:transparent}}
.hs{{background:rgba(15,18,24,.82);border:1px solid #3d7bff;border-radius:14px;
padding:3px 10px;font-size:12px;white-space:nowrap;cursor:pointer;
transform:translateY(-50%);backdrop-filter:blur(4px)}}
.hs::before{{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;
background:#ff7a1a;margin-right:6px;vertical-align:middle}}
.hs[data-visible=false]{{opacity:.25}}
#panel{{position:fixed;left:20px;top:18px;max-width:340px}}
#panel h1{{margin:0;font-size:30px;letter-spacing:1px}}
#panel p{{margin:4px 0 12px;color:#8fb4ff}}
.cards{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}
.card{{background:rgba(29,33,41,.8);border-radius:10px;padding:8px 12px}}
.card span{{font-size:11px;color:#8a93a3}}.card b{{display:block;font-size:17px}}
#bar{{position:fixed;right:20px;top:18px;display:flex;gap:8px}}
button{{background:#1d2129;color:#e8eaed;border:1px solid #333a46;border-radius:8px;
padding:6px 12px;cursor:pointer}}button:hover{{border-color:#3d7bff}}
</style>
<model-viewer id="mv" src="WDH1.glb" camera-controls auto-rotate auto-rotate-delay="1500"
 rotation-per-second="18deg" shadow-intensity="1" exposure="1.05"
 environment-image="neutral" camera-orbit="35deg 75deg auto" interaction-prompt="none">
{hotspots}
</model-viewer>
<div id="panel"><h1>WDH-1</h1><p id="sub">轮式双臂人形机器人</p><div class="cards">
{cards}</div></div>
<div id="bar"><button id="lang">EN</button><button id="rot">⏸</button>
<button id="hsb">标注</button></div>
<script>
const mv=document.getElementById('mv');let zh=true,show=true;
document.getElementById('lang').onclick=e=>{{zh=!zh;e.target.textContent=zh?'EN':'中';
document.getElementById('sub').textContent=zh?'轮式双臂人形机器人':'Wheeled Dual-Arm Humanoid';
document.querySelectorAll('.hs').forEach(h=>h.textContent=zh?h.dataset.zh:h.dataset.en);}};
document.getElementById('rot').onclick=e=>{{mv.autoRotate=!mv.autoRotate;
e.target.textContent=mv.autoRotate?'⏸':'▶';}};
document.getElementById('hsb').onclick=()=>{{show=!show;
document.querySelectorAll('.hs').forEach(h=>h.style.display=show?'':'none');}};
document.querySelectorAll('.hs').forEach(h=>h.onclick=()=>{{
mv.cameraTarget=h.dataset.position;mv.cameraOrbit='auto auto 1.2m';mv.autoRotate=false;}});
</script></html>
"""


def build(d):
    hs = []
    p = os.path.join(d, "WDH1_hotspots.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            hs = json.load(f)
    s = {}
    p = os.path.join(d, "WDH1_summary.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            s = json.load(f)
    spots = []
    for i, h in enumerate(hs):
        pos = " ".join(f"{v}m" for v in h["pos"])
        spots.append(f'<button class="hs" slot="hotspot-{i}" data-position="{pos}" '
                     f'data-normal="0m 1m 0m" data-zh="{html.escape(h["zh"])}" '
                     f'data-en="{html.escape(h["en"])}">{html.escape(h["zh"])}</button>')
    size = s.get("bbox_m", {}).get("size", [0, 0, 0])
    jt = s.get("joints_by_type", {})
    cards = "".join(f'<div class="card"><span>{k}</span><b>{v}</b></div>' for k, v in (
        ("质量", f"{s.get('total_mass_kg', '-')} kg"),
        ("高度", f"{size[2]:.2f} m"),
        ("关节", f"{sum(jt.values())}"),
        ("物料", f"{s.get('unique_parts', '-')}")))
    out = os.path.join(d, "WDH1_viewer.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(PAGE.format(mv=MV, hotspots="\n".join(spots), cards=cards))
    return out


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
