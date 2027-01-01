"""渲染图自检: 统计每张图的亮度 / 前景占比 / 前景包围框, 用于确认相机取景与曝光。
用法: blender -b -P blender/check_renders.py
"""
import bpy
import os
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
REN = os.path.normpath(os.path.join(HERE, "..", "deliverables", "renders"))

for path in sorted(glob.glob(os.path.join(REN, "*.png"))):
    img = bpy.data.images.load(path)
    w, h = img.size
    px = list(img.pixels)
    lum = [0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2] for i in range(0, len(px), 4)]
    bg = sorted(lum[:w])[w // 2]  # 底行中位数近似为地面
    top_bg = sorted(lum[-w:])[w // 2]
    fg = [(i % w, i // w) for i, l in enumerate(lum)
          if abs(l - bg) > 0.12 and abs(l - top_bg) > 0.12]
    mean = sum(lum) / len(lum)
    clip = sum(1 for l in lum if l > 0.98) / len(lum)
    if fg:
        xs, ys = [p[0] for p in fg], [p[1] for p in fg]
        box = (min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h)
    else:
        box = None
    print(f"{os.path.basename(path):18s} {w}x{h} mean={mean:.3f} clip={clip:.4f} "
          f"fg={len(fg) / len(lum):.3f} bbox(x0,y0,x1,y1)={tuple(round(b, 2) for b in box) if box else None}")
