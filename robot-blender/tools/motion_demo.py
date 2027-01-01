"""
动作演示 + 动态干涉（Blender 内运行，需先生成 .blend）：

    blender -b WDH1_wheeled_humanoid.blend -P tools/motion_demo.py -- [--render]

1. 两段关节空间关键帧动作：
   - 取货架：升降上升 → 双臂前伸到货架高度 → 手指抓取 → 收回
   - 搬箱子：弯腰 + 升降下降 → 双臂内收夹箱 → 起身
   关节角均在 JOINT_RULES 限位内（关节 Empty 已带 LIMIT 约束）
2. 每隔 STEP 帧做一次干涉检查（与 --check 相同规则），输出 WDH1_motion_report.txt
3. 另存 WDH1_motion.blend（带动画，可在 GUI 播放）；--render 输出 MP4
"""
import os
import sys

import bpy

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import wdh1_eng as eng  # noqa: E402

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
STEP = 6
FPS = 24
ARM_J = ["J1_shoulder_pitch", "J2_shoulder_roll", "J3_upperarm_yaw", "J4_elbow",
         "J5_forearm_yaw", "J6_wrist_pitch", "J7_wrist_roll"]

# (帧, 姿态) —— 姿态键与 build_robot.POSE 相同；未列出的键沿用上一关键帧
SHELF = [
    (1, {"lift": 0.0, "waist_pitch": 8, "arm_L": [-30, 8, 0, -70, 0, -15, 0],
         "arm_R": [-30, -8, 0, -70, 0, -15, 0], "finger": 18, "neck_pitch": 10}),
    (30, {"lift": 0.14, "neck_pitch": 20}),
    (60, {"arm_L": [-80, 10, 0, -30, 0, -40, 0], "arm_R": [-80, -10, 0, -30, 0, -40, 0]}),
    (80, {"finger": 55}),     # 抓取（末节 88°）；>62 时空握指尖会碰掌垫
    (110, {"arm_L": [-45, 10, 0, -90, 0, -20, 0], "arm_R": [-45, -10, 0, -90, 0, -20, 0]}),
    (140, {"lift": 0.0, "neck_pitch": 10}),
]
BOX = [
    (150, {"finger": 18}),
    (180, {"lift": -0.09, "waist_pitch": 45, "neck_pitch": 30,
           "arm_L": [-60, 25, 0, -40, 0, 0, 0], "arm_R": [-60, -25, 0, -40, 0, 0, 0]}),
    (210, {"arm_L": [-60, 5, 0, -45, 0, 0, 0], "arm_R": [-60, -5, 0, -45, 0, 0, 0],
           "finger": 50}),
    (250, {"lift": 0.05, "waist_pitch": 5, "neck_pitch": 10,
           "arm_L": [-40, 5, 0, -80, 0, 0, 0], "arm_R": [-40, -5, 0, -80, 0, 0, 0]}),
    (280, {"lift": 0.0, "finger": 18,
           "arm_L": [-30, 8, 0, -70, 0, -15, 0], "arm_R": [-30, -8, 0, -70, 0, -15, 0]}),
]


def targets(pose):
    """姿态 → [(关节物体, 轴索引, 值, 'rot'/'loc')]"""
    out = []
    o = bpy.data.objects

    def add(nm, ax, v, kind="rot"):
        if nm in o:
            out.append((o[nm], "XYZ".index(ax), v, kind))
    for k, ax in (("waist_yaw", "Z"), ("waist_pitch", "Y"), ("neck_yaw", "Z"),
                  ("neck_pitch", "Y")):
        if k in pose:
            add(k, ax, pose[k])
    if "lift" in pose:
        add("lift", "Z", float(o["lift"].get("wdh_zero", 0.2)) + pose["lift"], "loc")
    for side, s in (("L", 1), ("R", -1)):
        if "arm_" + side in pose:
            for i, v in enumerate(pose["arm_" + side]):
                add(f"arm_{side}_{ARM_J[i]}", "YXZYZYZ"[i], v)
        if "finger" in pose:
            c = pose["finger"]
            for fn in [f"finger{i}" for i in range(4)] + ["thumb"]:
                k = 1.2 if fn == "thumb" else 1.0
                for jj in range(3):
                    add(f"arm_{side}_hand_{fn}_j{jj}", "X", -s * c * k * (1 + 0.3 * jj))
    return out


def key_all(seq):
    import math
    for frame, pose in seq:
        for ob, ai, v, kind in targets(pose):
            if kind == "rot":
                r = list(ob.rotation_euler)
                r[ai] = math.radians(v)
                ob.rotation_euler = r
                ob.keyframe_insert("rotation_euler", index=ai, frame=frame)
            else:
                l_ = list(ob.location)
                l_[ai] = v
                ob.location = l_
                ob.keyframe_insert("location", index=ai, frame=frame)


def main():
    sc = bpy.context.scene
    # 从第 1 帧开始：先把所有目标关节在第 1 帧打上当前值，保证插值起点正确
    key_all(SHELF + BOX)
    sc.frame_start, sc.frame_end = 1, BOX[-1][0]
    sc.render.fps = FPS
    lines, total = [], 0
    for f in range(sc.frame_start, sc.frame_end + 1, STEP):
        sc.frame_set(f)
        hits, n, nb = eng._interference_hits(eng.collect())
        total += len(hits)
        lines.append(f"帧 {f:4d}: 干涉 {len(hits)} 对\n")
        for h in hits[:10]:
            lines.append(f"    {h[0]}/{h[1]} <-> {h[2]}/{h[3]}  ({h[4]} 面片对)\n")
        print(f"[WDH-1 motion] 帧 {f}: {len(hits)} 对")
    rp = os.path.join(HERE, "WDH1_motion_report.txt")
    with open(rp, "w", encoding="utf-8") as fo:
        fo.write("WDH-1 动作演示动态干涉报告（取货架 1–140 帧，搬箱子 150–280 帧）\n")
        fo.write(f"采样间隔 {STEP} 帧，累计干涉 {total} 对\n\n")
        fo.writelines(lines)
    sc.frame_set(1)
    bp = os.path.join(HERE, "WDH1_motion.blend")
    bpy.ops.wm.save_as_mainfile(filepath=bp, copy=True)
    print(f"[WDH-1 motion] 累计干涉 {total} 对 → {rp}；动画 → {bp}")
    if "--render" in ARGS:
        sc.render.image_settings.file_format = "FFMPEG"
        sc.render.ffmpeg.format = "MPEG4"
        sc.render.ffmpeg.codec = "H264"
        sc.render.resolution_x, sc.render.resolution_y = 960, 720
        sc.render.filepath = os.path.join(HERE, "WDH1_motion.mp4")
        bpy.ops.render.render(animation=True)


main()
