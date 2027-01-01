"""
WDH-1 轮式双臂人形机器人 —— 设计参数
单位: 米 / 角度(度)。坐标系: Z 向上, 机器人正前方为 -Y, 机器人左侧为 +X。
修改本文件后重新运行 build_robot.py 即可重新生成全部交付物。
"""

ROBOT_NAME = "WDH-1"
ROBOT_FULL_NAME = "Wheeled Dual-arm Humanoid, Gen 1"
ROBOT_MODEL = "WDH-1S"  # 仿真线；契约 I9 要求 spec.json 带这个字段

# ---------------------------------------------------------------- 移动底盘
BASE = dict(
    width=0.50,          # X 方向
    length=0.62,         # Y 方向
    clearance=0.06,      # 离地间隙
    shell_bottom=0.14,   # 白色外壳下沿
    top=0.30,            # 底盘顶面高度
)
# 4 轮麦克纳姆全向底盘 (X 型布置)
WHEEL = dict(radius=0.085, width=0.07, x=0.29, y=0.20, rollers=9, roller_r=0.015)

# ---------------------------------------------------------------- 升降 / 腰部
LIFT = dict(y=0.02, z0=0.30, sleeve_top=0.60)
WAIST_Z = 0.86

# ---------------------------------------------------------------- 躯干 / 头部
CHEST = dict(width=0.40, depth=0.24, height=0.30, center_z=1.18)
NECK_Z = 1.335
NECK_PITCH_Z = 1.41
HEAD = dict(width=0.24, depth=0.21, height=0.17, center_z=1.50)

# ---------------------------------------------------------------- 手臂 (左臂, 右臂按 X 镜像)
# 每项是相对上一个关节的偏移
ARM = dict(
    shoulder_x=0.25, shoulder_z=1.25,
    roll_dx=0.09,
    yaw_dz=-0.12,
    elbow_dz=-0.19,
    wrist_yaw_dz=-0.18,
    wrist_pitch_dz=-0.05,
    wrist_roll_dz=-0.03,
    finger_dx=0.032, finger_dz=-0.062,
)

# ---------------------------------------------------------------- 关节限位
# (轴, 下限, 上限)。转动关节单位为度, 移动关节单位为米。
BODY_LIMITS = {
    "lift":        ("Z", 0.0, 0.20),
    "waist_pitch": ("X", -15, 45),
    "neck_yaw":    ("Z", -90, 90),
    "neck_pitch":  ("X", -30, 40),
}
# 左臂限位; 右臂中绕 Y / Z 轴的关节自动镜像
ARM_LIMITS = {
    "shoulder_pitch": ("X", -180, 60),
    "shoulder_roll":  ("Y", -100, 10),
    "shoulder_yaw":   ("Z", -150, 150),
    "elbow":          ("X", -145, 0),
    "wrist_yaw":      ("Z", -170, 170),
    "wrist_pitch":    ("X", -90, 90),
    "wrist_roll":     ("Z", -170, 170),
}
FINGER_LIMITS = {"a": (-0.015, 0.018), "b": (-0.018, 0.015)}  # 沿 X 的行程 (m)

# ---------------------------------------------------------------- 姿态
# "ready" 为交付默认姿态 (左臂取值, 右臂自动镜像)
POSE_READY = {
    "lift": 0.04,
    "waist_pitch": 3,
    "neck_pitch": 8,
    "shoulder_pitch": -20,
    "shoulder_roll": -7,
    "elbow": -65,
    "wrist_pitch": 12,
}

# 演示动画: 右手挥手 + 头部跟随 (帧, {关节: 值}), 未列出的关节保持 ready
DEMO_ANIMATION = [
    (1,   {}),
    (30,  {"shoulder_pitch_R": -155, "shoulder_roll_R": 15, "elbow_R": -30, "neck_yaw": -20, "neck_pitch": -5}),
    (42,  {"shoulder_pitch_R": -155, "shoulder_roll_R": 15, "elbow_R": -10, "neck_yaw": -20, "neck_pitch": -5}),
    (54,  {"shoulder_pitch_R": -155, "shoulder_roll_R": 15, "elbow_R": -50, "neck_yaw": -20, "neck_pitch": -5}),
    (66,  {"shoulder_pitch_R": -155, "shoulder_roll_R": 15, "elbow_R": -10, "neck_yaw": -20, "neck_pitch": -5}),
    (78,  {"shoulder_pitch_R": -155, "shoulder_roll_R": 15, "elbow_R": -50, "neck_yaw": -20, "neck_pitch": -5}),
    (100, {}),
    (120, {}),
]

# ---------------------------------------------------------------- 材质 (Principled BSDF 输入)
MATERIALS = {
    "shell_white":    {"Base Color": (0.86, 0.87, 0.89, 1), "Roughness": 0.38,
                       "Coat Weight": 0.35, "Coat Roughness": 0.15},
    "frame_graphite": {"Base Color": (0.045, 0.048, 0.052, 1), "Metallic": 0.5, "Roughness": 0.42},
    "joint_alu":      {"Base Color": (0.62, 0.64, 0.67, 1), "Metallic": 1.0, "Roughness": 0.30},
    "accent_orange":  {"Base Color": (1.0, 0.32, 0.04, 1), "Roughness": 0.40},
    "rubber_black":   {"Base Color": (0.018, 0.018, 0.02, 1), "Roughness": 0.85},
    "visor_glass":    {"Base Color": (0.005, 0.006, 0.008, 1), "Roughness": 0.06,
                       "Coat Weight": 1.0, "Coat Roughness": 0.02},
    "lens_black":     {"Base Color": (0.01, 0.01, 0.012, 1), "Metallic": 0.8, "Roughness": 0.10},
    "led_cyan":       {"Base Color": (0.1, 0.7, 1.0, 1), "Emission Color": (0.1, 0.75, 1.0, 1),
                       "Emission Strength": 8.0},
    "estop_red":      {"Base Color": (0.75, 0.02, 0.02, 1), "Roughness": 0.30},
    "estop_yellow":   {"Base Color": (0.95, 0.75, 0.05, 1), "Roughness": 0.40},
}

# ---------------------------------------------------------------- 渲染
RENDER = dict(samples=96, resolution=(1600, 1200), fps=30, frame_end=120)
