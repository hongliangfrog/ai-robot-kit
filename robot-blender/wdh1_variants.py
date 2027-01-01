"""
WDH-1 产品家族变体定义（R40，见 iterations/R40_family.md）。

字段：
  base      swerve | diff | mecanum        底盘构型
  torso     lift | fold | fixed            躯干高度调节
  arm_dof   7 | 6                          手臂自由度（6 自由度去掉 J5 前臂偏航）
  ee        hand | gripper                 末端
  arm_scale 手臂连杆长度系数
  base_scale 底盘长宽系数
  title     名称（报告、海报用）
"""
DEFAULT = "wdh1"

VARIANTS = {
    "wdh1": dict(base="swerve", torso="lift", arm_dof=7, ee="hand", arm_scale=1.0,
                 base_scale=1.0, title=("WDH-1 Flagship", "WDH-1 旗舰版 · 舵轮 + 升降")),
    "wdh1-diff": dict(base="diff", torso="lift", arm_dof=7, ee="hand", arm_scale=1.0,
                      base_scale=0.92, title=("WDH-1 D", "WDH-1 D · 差速服务版")),
    "wdh1-mecanum": dict(base="mecanum", torso="lift", arm_dof=7, ee="hand", arm_scale=1.0,
                         base_scale=1.0, title=("WDH-1 M", "WDH-1 M · 麦轮科研版")),
    "wdh1-fold": dict(base="swerve", torso="fold", arm_dof=7, ee="hand", arm_scale=1.0,
                      base_scale=1.0, title=("WDH-1 F", "WDH-1 F · 折叠腿版")),
    "wdh1-lite": dict(base="diff", torso="fixed", arm_dof=6, ee="gripper", arm_scale=0.9,
                      base_scale=0.85, title=("WDH-1 Lite", "WDH-1 Lite · 轻量教育版")),
    "wdh1-pro": dict(base="swerve", torso="fold", arm_dof=7, ee="hand", arm_scale=1.15,
                     base_scale=1.05, title=("WDH-1 Pro", "WDH-1 Pro · 长臂科研版")),
}


def get(args):
    name = DEFAULT
    if "--variant" in args:
        i = args.index("--variant")
        if i + 1 < len(args):
            name = args[i + 1]
    if name not in VARIANTS:
        raise SystemExit(f"[WDH-1] 未知变体 {name}，可选: {', '.join(VARIANTS)}")
    v = dict(VARIANTS[name])
    v["name"] = name
    return v
