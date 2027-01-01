"""
R39 一键交付包：产物 → WDH1_delivery_<日期>.zip + MANIFEST.txt（大小 + sha256）

    python3 tools/package.py [产物目录] [--no-blend]
"""
import datetime
import glob
import hashlib
import os
import sys
import zipfile

PATTERNS = ["WDH1_*.png", "WDH1_*.mp4", "WDH1_*.html", "WDH1_*.csv", "WDH1_*.json",
            "WDH1_*.txt", "WDH1.glb", "urdf/WDH1.urdf", "urdf/meshes/*.stl",
            "turntable/*.png", "film/*.png", "*.md", "iterations/*.md", "components/*.md"]
BLENDS = ["WDH1_wheeled_humanoid.blend", "WDH1_exploded.blend", "WDH1_motion.blend"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(d, with_blend=True):
    files = []
    for pat in PATTERNS + (BLENDS if with_blend else []):
        files += sorted(glob.glob(os.path.join(d, pat)))
    files = [f for f in dict.fromkeys(files) if os.path.isfile(f)
             and "_delivery_" not in f]
    stamp = datetime.date.today().isoformat()
    zp = os.path.join(d, f"WDH1_delivery_{stamp}.zip")
    lines = [f"WDH-1 交付包 {stamp}", f"文件数 {len(files)}", ""]
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            rel = os.path.relpath(f, d)
            z.write(f, rel)
            lines.append(f"{os.path.getsize(f):>12,}  {sha256(f)}  {rel}")
        z.writestr("MANIFEST.txt", "\n".join(lines) + "\n")
    return zp, len(files)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    d = args[0] if args else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    zp, n = build(d, "--no-blend" not in sys.argv)
    print(f"{n} 个文件 → {zp}（{os.path.getsize(zp) / 1e6:.1f} MB）")
