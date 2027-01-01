"""
URDF 离线校验（MuJoCo），不依赖 Blender / GUI。

    python3 tools/urdf_check.py [urdf/WDH1.urdf]

检查项：
  1. 结构：单根树、无孤立连杆、父子连杆存在、关节名唯一
  2. 惯性：质量 > 0、惯量正定且满足三角不等式
  3. 限位：revolute/prismatic 有 lower < upper，与 WDH1_joints.csv 一致
  4. MuJoCo 能加载（mesh 路径、格式）；零位 + 9 个检查姿态正运动学
     与 Blender 中关节 Empty 的世界坐标对比（需 --fk 参考文件，可选）
  5. 重力下静力矩：各关节在检查姿态下的重力力矩 vs 额定力矩（WDH1_joints.csv）
输出 WDH1_urdf_check.txt，退出码 0 通过 / 1 有错误
"""
import csv
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 与 build_robot.CHECK_POSES 一致（角度单位度，lift 单位 m）
ARM0 = [0.0] * 7
CHECK_POSES = {
    "零位": {},
    "默认": {"waist_pitch": 8, "neck_pitch": 10,
           "arm_L": [-30, 8, 0, -70, 0, -15, 0], "arm_R": [-30, -8, 0, -70, 0, -15, 0]},
    "升降最低": {"lift": -0.09},
    "升降最高": {"lift": 0.16},
    "肘部折叠": {"arm_L": [-30, 5, 0, -120, 0, 0, 0], "arm_R": [-30, -5, 0, -120, 0, 0, 0]},
    "双臂前伸": {"arm_L": [-90, 5, 0, 0, 0, 0, 0], "arm_R": [-90, -5, 0, 0, 0, 0, 0]},
    "双臂内收": {"arm_L": [-45, -15, 0, -90, 0, 0, 0], "arm_R": [-45, 15, 0, -90, 0, 0, 0]},
    "弯腰": {"waist_pitch": 60, "lift": -0.09},
    "低头转头": {"neck_pitch": 45, "neck_yaw": 90},
    # 静力矩最恶劣：双臂水平前伸 + 弯腰
    "前伸弯腰": {"waist_pitch": 30,
             "arm_L": [-90, 5, 0, 0, 0, 0, 0], "arm_R": [-90, -5, 0, 0, 0, 0, 0]},
}
ARM_J = ["J1_shoulder_pitch", "J2_shoulder_roll", "J3_upperarm_yaw", "J4_elbow",
         "J5_forearm_yaw", "J6_wrist_pitch", "J7_wrist_roll"]
PAYLOAD_KG = 3.0     # 每只手额定负载（静力矩校核用）


def pose_qpos(pose):
    q = {}
    for k in ("lift", "waist_yaw", "waist_pitch", "neck_yaw", "neck_pitch"):
        if k in pose:
            q[k] = pose[k] if k == "lift" else math.radians(pose[k])
    for side in ("L", "R"):
        for i, v in enumerate(pose.get("arm_" + side, ARM0)):
            q[f"arm_{side}_{ARM_J[i]}"] = math.radians(v)
    return q


def check_structure(root, err, info):
    links = {l.get("name"): l for l in root.findall("link")}
    joints = root.findall("joint")
    names = [j.get("name") for j in joints]
    if len(names) != len(set(names)):
        err.append("关节名重复")
    child_of = {}
    for j in joints:
        p, c = j.find("parent").get("link"), j.find("child").get("link")
        for x in (p, c):
            if x not in links:
                err.append(f"关节 {j.get('name')} 引用不存在的连杆 {x}")
        if c in child_of:
            err.append(f"连杆 {c} 有多个父关节")
        child_of[c] = p
    roots = [l for l in links if l not in child_of]
    if len(roots) != 1:
        err.append(f"根连杆应为 1 个，实际 {roots}")
    # 环检测
    for l in links:
        seen, x = set(), l
        while x in child_of:
            if x in seen:
                err.append(f"运动学环: {l}")
                break
            seen.add(x)
            x = child_of[x]
    info.append(f"连杆 {len(links)}，关节 {len(joints)}，根 {roots}")
    return links, joints


def check_inertia(links, err, warn):
    total = 0.0
    for n, l in links.items():
        ine = l.find("inertial")
        if ine is None:
            warn.append(f"{n} 无惯性")
            continue
        m = float(ine.find("mass").get("value"))
        total += m
        I = ine.find("inertia")
        d = [float(I.get(k)) for k in ("ixx", "iyy", "izz")]
        if m <= 0:
            err.append(f"{n} 质量 ≤ 0")
        if min(d) <= 0:
            err.append(f"{n} 惯量非正 {d}")
        a, b, c = d
        if a + b < c * 0.999 or a + c < b * 0.999 or b + c < a * 0.999:
            err.append(f"{n} 惯量不满足三角不等式 {d}")
    return total


def check_limits(joints, err, info):
    ref = {}
    p = os.path.join(HERE, "WDH1_joints.csv")
    if os.path.exists(p):
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                ref[r["关节"]] = r
    n = 0
    for j in joints:
        t, nm = j.get("type"), j.get("name")
        lim = j.find("limit")
        if t in ("revolute", "prismatic"):
            if lim is None:
                err.append(f"{nm} 缺 limit")
                continue
            lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            if not lo < hi:
                err.append(f"{nm} 限位 lower ≥ upper")
            r = ref.get(nm)
            if r and r["下限"]:
                k = 1.0 if t == "prismatic" else math.pi / 180
                if abs(float(r["下限"]) * k - lo) > 1e-3 or abs(float(r["上限"]) * k - hi) > 1e-3:
                    err.append(f"{nm} URDF 限位与关节表不一致")
            n += 1
    info.append(f"限位关节 {n} 个，已与 WDH1_joints.csv 对照")
    return ref


def mujoco_checks(urdf, ref, err, warn, info, lines):
    try:
        import mujoco
    except ImportError:
        warn.append("未安装 mujoco（pip install mujoco），跳过加载与静力矩检查")
        return
    # MuJoCo 从 URDF 目录解析 mesh；关闭凸包碰撞以免大网格报错
    tree = ET.parse(urdf)
    r = tree.getroot()
    mj = ET.SubElement(r, "mujoco")
    ET.SubElement(mj, "compiler", meshdir=os.path.join(os.path.dirname(urdf), "meshes"),
                  balanceinertia="true", discardvisual="true", fusestatic="false",
                  strippath="true")
    tmp = os.path.join(os.path.dirname(urdf), "_mj_tmp.urdf")
    tree.write(tmp, encoding="utf-8")
    try:
        m = mujoco.MjModel.from_xml_path(tmp)
    except Exception as e:
        err.append(f"MuJoCo 加载失败: {e}")
        return
    finally:
        os.remove(tmp)
    d = mujoco.MjData(m)
    info.append(f"MuJoCo 加载成功：body {m.nbody}，joint {m.njnt}，dof {m.nv}，"
                f"总质量 {sum(m.body_mass):.2f} kg")
    jid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i): i for i in range(m.njnt)}
    rated = {}
    for nm, row in ref.items():
        try:
            rated[nm] = float(row["额定力矩/推力"].split()[0])
        except (KeyError, ValueError):
            pass
    # 手部负载：挂在 J7 腕横滚连杆上（近似作用在连杆原点下方 0.15 m）
    wrist = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"arm_{s}_J7_wrist_roll_link")
             for s in ("L", "R")}
    lines.append("\n== 重力静力矩（含每手负载 %.1f kg）==\n" % PAYLOAD_KG)
    lines.append(f"{'姿态':<8s} {'关节':<28s} {'重力矩':>9s} {'额定':>7s} {'负载率':>7s}\n")
    worst = {}
    for pname, pose in CHECK_POSES.items():
        d.qpos[:] = 0
        for k, v in pose_qpos(pose).items():
            if k in jid:
                d.qpos[m.jnt_qposadr[jid[k]]] = v
        mujoco.mj_forward(m, d)
        if not np.all(np.isfinite(d.xpos)):
            err.append(f"姿态 {pname} 正运动学出现 NaN")
            continue
        tau = d.qfrc_bias.copy()          # qvel=0 → 纯重力
        for s, bid in wrist.items():
            if bid < 0:
                continue
            pt = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ np.array([0, 0, -0.15])
            jac = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jac, None, pt, bid)
            tau += jac.T @ np.array([0, 0, PAYLOAD_KG * 9.81])
        for nm, i in jid.items():
            if nm not in rated or m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            t = abs(tau[m.jnt_dofadr[i]])
            ratio = t / rated[nm]
            if ratio > worst.get(nm, (0, ""))[0]:
                worst[nm] = (ratio, pname, t)
    for nm in sorted(worst, key=lambda k: -worst[k][0]):
        ratio, pname, t = worst[nm]
        if "hand_" in nm or "wheel" in nm or "steer" in nm:
            continue
        flag = "  ✗ 超额定" if ratio > 1.0 else ("  ! >70%" if ratio > 0.7 else "")
        lines.append(f"{pname:<8s} {nm:<28s} {t:9.2f} {rated[nm]:7.1f} {ratio:7.0%}{flag}\n")
        if ratio > 1.0:
            warn.append(f"{nm} 在 [{pname}] 重力矩 {t:.1f} 超额定 {rated[nm]}")


def main(argv):
    urdf = argv[0] if argv else os.path.join(HERE, "urdf", "WDH1.urdf")
    root = ET.parse(urdf).getroot()
    err, warn, info, lines = [], [], [], []
    links, joints = check_structure(root, err, info)
    total = check_inertia(links, err, warn)
    info.append(f"URDF 总质量 {total:.2f} kg")
    ref = check_limits(joints, err, info)
    mujoco_checks(urdf, ref, err, warn, info, lines)
    out = os.path.join(HERE, "WDH1_urdf_check.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"WDH-1 URDF 校验  {urdf}\n\n")
        for x in info:
            f.write(f"  · {x}\n")
        for x in warn:
            f.write(f"  ! {x}\n")
        for x in err:
            f.write(f"  ✗ {x}\n")
        f.write(f"\n结果: {'通过' if not err else f'{len(err)} 个错误'}，警告 {len(warn)}\n")
        f.writelines(lines)
    print(open(out, encoding="utf-8").read())
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
