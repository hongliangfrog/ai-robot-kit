#!/usr/bin/env python3
"""上机就绪检查（路线图 A1）：只读配置文件，逐项检查"这套配置能不能上机、还差什么、怎么补"。

    python tools/preflight.py --experiment humanoid_real            # 真机：列出全部缺项和修复命令
    python tools/preflight.py --experiment humanoid_general --generalist
    python tools/preflight.py --experiment humanoid_real --json     # 机器可读（部署脚本 / CI 用）

不连接任何设备、不启动仿真，秒级完成。检查项：
- 实验 / 机器人 / 导航 / 安全配置能加载，引用的文件存在；
- 真机：标定文件（外参、关节限位）存在且不是模板值；地图存在；地点不是模板占位值；
- 通用模式：world.surfaces 已登记、每张台面有操作点且操作点是已知地点、词表存在；
- 感知：物体原型库存在；颜色标定（真机建议）；
- 安全：底盘安全配置 require_battery、急停配置；
- 驱动依赖（真机）：pyserial / rplidar / pyrealsense2 / lerobot 是否可导入。

退出码：0 = 全部通过（可有警告）；1 = 有阻塞项。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _src in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(_src))

from emb_core.config import load_experiment, load_nav, load_yaml

TEMPLATE_PLACES = {
    "home": (0.0, 0.0),
    "charger": (0.5, 0.0),
    "table": (2.0, 1.0),
    "counter": (1.0, 3.0),
}


@dataclass
class Check:
    name: str
    level: str  # ok / warn / fail
    detail: str
    fix: str = ""


class Report:
    def __init__(self) -> None:
        self.items: list[Check] = []

    def ok(self, name: str, detail: str = "") -> None:
        self.items.append(Check(name, "ok", detail))

    def warn(self, name: str, detail: str, fix: str = "") -> None:
        self.items.append(Check(name, "warn", detail, fix))

    def fail(self, name: str, detail: str, fix: str = "") -> None:
        self.items.append(Check(name, "fail", detail, fix))

    strict: bool = False  # 迭代 v25：警告也阻塞（发版 / 出厂门禁）
    allow: frozenset[str] = frozenset()  # 严格模式下豁免的检查名

    def waived(self, c: Check) -> bool:
        return self.strict and c.level == "warn" and c.name in self.allow

    @property
    def blocking(self) -> list[Check]:
        return [
            c
            for c in self.items
            if c.level == "fail" or (self.strict and c.level == "warn" and c.name not in self.allow)
        ]

    def render(self) -> str:
        mark = {"ok": "✓", "warn": "!", "fail": "✗"}
        lines = []
        for c in self.items:
            tag = "（已豁免）" if self.waived(c) else ""
            lines.append(f" {mark[c.level]} {c.name}{tag}：{c.detail}")
            if c.fix and c.level != "ok":
                lines.append(f"     → {c.fix}")
        n_fail, n_warn = len(self.blocking), sum(c.level == "warn" for c in self.items)
        lines.append("")
        mode = "（严格模式：警告也阻塞）" if self.strict else ""
        lines.append(("可以上机" if not n_fail else f"还不能上机：{n_fail} 个阻塞项") + mode)
        if n_warn and not self.strict:
            lines.append(f"{n_warn} 个警告（不阻塞，但建议处理）")
        return "\n".join(lines)


def _is_template_places(places: Mapping[str, Any]) -> bool:
    hits = 0
    for k, (x, y) in TEMPLATE_PLACES.items():
        p = places.get(k)
        if (
            p
            and abs(float(p.get("x_m", 99)) - x) < 1e-6
            and abs(float(p.get("y_m", 99)) - y) < 1e-6
        ):
            hits += 1
    return hits >= 3


def check_world(r: Report, nav: Mapping[str, Any], configs: Path) -> None:
    world = dict(nav.get("world") or {})
    surfaces = dict(world.get("surfaces") or {})
    places = dict(nav.get("places") or {})
    if not surfaces:
        r.fail(
            "台面登记（通用模式）",
            "导航配置没有 world.surfaces",
            "建图、标地点后运行 python tools/register_surfaces.py --experiment <实验>，确认草稿后填入 world.surfaces",
        )
        return
    bad = []
    for sid, s in surfaces.items():
        b = list(s.get("bounds_xy_m") or [])
        if len(b) != 4 or not (b[0] < b[2] and b[1] < b[3]):
            bad.append(f"{sid}: bounds_xy_m 非法")
        if not s.get("z_m"):
            bad.append(f"{sid}: 缺 z_m")
        if not s.get("place"):
            bad.append(f"{sid}: 缺操作点 place")
        elif s["place"] not in places:
            bad.append(f"{sid}: 操作点 {s['place']!r} 不是已知地点")
        if not s.get("names"):
            bad.append(f'{sid}: 缺中文叫法 names（用户说"餐桌"时靠它）')
    if bad:
        r.fail("台面登记（通用模式）", "；".join(bad), "修改导航配置 world.surfaces")
    else:
        r.ok("台面登记（通用模式）", f"{len(surfaces)} 张台面：{', '.join(surfaces)}")
    vocab = configs / "task" / f"{world.get('vocabulary', 'generalist')}.yaml"
    if not vocab.is_file():
        r.fail(
            "词表",
            f"{vocab.relative_to(ROOT)} 不存在",
            "从 configs/task/generalist.yaml 复制一份按场所修改",
        )
    else:
        v = load_yaml(vocab)
        unknown = {
            sid for sid in set(dict(v.get("surfaces") or {}).values()) if sid not in surfaces
        }
        if unknown:
            r.warn(
                "词表",
                f"词表里的台面 {sorted(unknown)} 在 world.surfaces 中不存在",
                f"修改 {vocab.relative_to(ROOT)} 的 surfaces 映射",
            )
        else:
            r.ok("词表", vocab.name)


def check_nav_schema(r: Report, nav: Mapping[str, Any], name: str) -> None:
    """集成待办 P1-1：与 assemble() 相同的 schema 校验，上机前就报出拼错的键。"""
    from emb_core.schema import NAV, nav_cross_checks, validate

    errs = validate(nav, NAV) + nav_cross_checks(nav)
    if errs:
        r.fail(
            "导航配置 schema",
            "；".join(errs[:5]) + (f"（共 {len(errs)} 条）" if len(errs) > 5 else ""),
            f"按 configs/nav/reference_full.yaml 修正 {name}",
        )
    else:
        r.ok("导航配置 schema", "通过")


# 迭代 v16：代码里默认关、但真机应该打开的保护（(配置路径, 期望, 说明)）
REAL_RECOMMENDED: tuple[tuple[str, Any, str], ...] = (
    ("collision_monitor", "present", "碰撞监控（独立于规划的最后一道速度裁剪）"),
    ("collision_monitor.min_valid_ratio", ">0", "激光静默失效（全 inf）时停车（v5）"),
    ("ssm.min_valid_ratio", ">0", "激光静默失效时 SSM 按最保守倍率（v7）"),
    ("velocity_smoother", "present", "速度平滑（避免急起急停）"),
    ("localization.output", "guarded", "定位跳变不进导航（v6）"),
)


def _get(d: Mapping[str, Any], dotted: str) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            return None
        cur = cur[part]
    return cur


def check_real_recommended(r: Report, nav: Mapping[str, Any]) -> None:
    """真机配置漏开保护项 → 警告（不阻塞：有的场地确实不需要，例如开阔场地不开 min_valid_ratio）。"""
    missing = []
    for path, want, why in REAL_RECOMMENDED:
        v = _get(nav, path)
        ok = (
            (v not in (None, False, {}, []))
            if want == "present"
            else (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0)
            if want == ">0"
            else v == want
        )
        if not ok:
            missing.append(f"{path}（{why}）")
    if missing:
        r.warn(
            "真机推荐保护项",
            "未开启：" + "；".join(missing),
            "参照 configs/nav/home_real_bringup.yaml 或 reference_full.yaml 补上",
        )
    else:
        r.ok("真机推荐保护项", f"{len(REAL_RECOMMENDED)} 项均已开启")


def check_devices(r: Report, robot: Mapping[str, Any], configs: Path) -> None:
    """集成待办 P5-2：本轮新增的设备与外参来源（只读配置，不连接设备）。"""
    base = dict(robot.get("base") or {})
    if base.get("type") == "canopen":
        ids = list(base.get("node_ids") or [])
        kin = dict(base.get("kinematics") or {})
        bus = dict(base.get("bus") or {})
        if not ids:
            r.fail(
                "CANopen 底盘",
                "未配置 node_ids",
                "robot.base.node_ids 与驱动器拨码地址一致，轮序与运动学一致",
            )
        elif kin.get("type", "diff") == "diff" and len(ids) != 2:
            r.fail(
                "CANopen 底盘",
                f"差速底盘需要 2 个节点，配置了 {len(ids)} 个",
                "检查 robot.base.node_ids",
            )
        elif bus.get("interface") == "loopback":
            r.warn(
                "CANopen 底盘",
                "bus.interface = loopback（虚拟从站，只能演练）",
                "真机改为 socketcan 并设 channel",
            )
        else:
            r.ok(
                "CANopen 底盘",
                f"节点 {ids}，{bus.get('interface', 'socketcan')}:{bus.get('channel', 'can0')}",
            )
            if importlib.util.find_spec("can") is None:
                r.fail(
                    "驱动依赖",
                    "缺 python-can（CANopen 底盘）",
                    "uv sync --all-packages --extra robot",
                )
    ft = dict(robot.get("ft_sensors") or {})
    for name, c in ft.items():
        c = dict(c or {})
        if c.get("type") == "sim":
            r.warn(
                f"力传感器（{name}）", "type = sim（仿真替身），真机读数恒为零", "换成实际厂商驱动"
            )
        else:
            r.ok(f"力传感器（{name}）", str(c.get("type")))
        r.warn(
            f"力传感器零偏（{name}）",
            "零偏需在每次上电、空载静止时标定（不落盘）",
            "EMB_HIL=1 make test-hil 中的 TestFtSensorConnectivity 会引导标零",
        )
    if not ft:
        r.ok("力传感器", "未配置（力控技能会报 no_force_sensor）")
    imu = dict(robot.get("imu") or {})
    if not imu:
        r.warn(
            "IMU",
            "未配置 robot.imu：航向只用轮速里程计，地毯 / 打滑时定位误差大",
            "接入 IMU 后配置 robot.imu",
        )
    elif imu.get("type") == "sim":
        r.warn("IMU", "type = sim（仿真替身，读的是仿真真值）", "换成实际厂商驱动")
    else:
        r.ok("IMU", str(imu.get("type")))
        r.warn(
            "IMU 零偏",
            "陀螺零偏需静止标定（emb_mapping.imu.calibrate_static）",
            "上电后静止 10 s 采集",
        )
    check_hardware_geometry(r, robot, configs)
    # 外参来源：URDF 优先，否则标定文件；两者都没有由"外参标定"项报阻塞
    if robot.get("urdf"):
        r.ok(
            "外参来源",
            f"URDF（{dict(robot['urdf']).get('file', robot['urdf'])}）；标定文件只覆盖相机",
        )
    elif robot.get("extrinsics"):
        r.ok("外参来源", f"标定文件 {robot['extrinsics']}")


def check_hardware_geometry(r: Report, robot: Mapping[str, Any], configs: Path) -> None:
    """迭代 v56 / v61 / v64：安全配置不宽于硬件；激光遮挡掩码与硬件几何一致。"""
    from emb_core.hardware import HardwareSpec, check_safety_config, default_spec_path

    p = default_spec_path(configs, str(robot.get("hardware", "wheeled_humanoid")))
    if not p.is_file():
        r.warn(
            "硬件描述",
            f"没有 {p.relative_to(ROOT)}",
            "按 configs/hardware/wheeled_humanoid.yaml 编写本机型的描述",
        )
        return
    spec = HardwareSpec.load(p)
    r.ok("硬件描述", f"{spec.name} rev {spec.revision}")
    safety = dict(robot.get("safety") or {})
    for arm, name in safety.items():
        f = configs / "safety" / f"{name}.json"
        if f.is_file():
            probs = check_safety_config(spec, json.loads(f.read_text(encoding="utf-8")))
            if probs:
                r.fail(
                    f"安全限位 vs 硬件（{arm}）",
                    "；".join(probs),
                    f"收紧 {f.name}（安全链必须比硬件更紧）",
                )
    from emb_core.sensor_geometry import lidar_self_occlusion

    occ = lidar_self_occlusion(spec)
    mask = list(dict(robot.get("lidar") or {}).get("mask_deg") or [])
    if occ and not mask:
        r.warn(
            "激光遮挡掩码",
            f"硬件几何显示自遮挡 {occ}（度），但 robot.lidar.mask_deg 为空",
            "把这些角度区间填进 mask_deg，否则躯干会被当成障碍",
        )


def check_building(r: Report, cfg: Mapping[str, Any]) -> None:
    """楼宇网关（product.floors.building）：只检查地址与密钥是否齐备，不发网络请求。"""
    import os

    fl = dict(dict(cfg.get("product") or {}).get("floors") or {})
    bc = dict(fl.get("building") or {})
    if not fl:
        return
    if not bc.get("url"):
        r.warn(
            "楼宇网关",
            "多楼层已配置但没有 building.url：换层需人工按电梯",
            "对接物业网关后填写 product.floors.building",
        )
        return
    from emb_apps.building import check_url

    try:
        check_url(str(bc["url"]))
    except Exception as exc:
        r.fail("楼宇网关", str(exc), "只允许 https 或本机地址")
        return
    if len(os.environ.get("EMB_BUILDING_SECRET", "")) < 16:
        r.fail(
            "楼宇网关",
            "环境变量 EMB_BUILDING_SECRET 未设置或不足 16 位",
            "在服务的环境文件中设置（不要写进配置）",
        )
    else:
        r.ok("楼宇网关", "地址与密钥齐备（连通性需在现场呼梯验证）")


def run(experiment: str, generalist: bool, configs: Path = ROOT / "configs") -> Report:
    r = Report()
    try:
        cfg = load_experiment(experiment, config_root=configs)
        r.ok("实验配置", experiment)
    except Exception as exc:
        r.fail(
            "实验配置",
            f"{type(exc).__name__}: {exc}",
            "检查 configs/experiment/ 下的文件与 defaults",
        )
        return r
    sim = bool(cfg.get("sim", False))
    robot = dict(cfg.get("robot") or {})

    # 导航
    nav_name = cfg.get("nav")
    nav: dict[str, Any] = {}
    if not nav_name:
        r.fail("导航配置", "实验配置没有 nav 字段", "在实验配置中加 nav: <configs/nav 下的名字>")
    else:
        p = configs / "nav" / f"{nav_name}.yaml"
        if not p.is_file():
            r.fail("导航配置", f"{p.relative_to(ROOT)} 不存在")
        else:
            # 分档真机配置用 extends 继承（home_real_bringup → home_real），必须用 load_nav 合并
            try:
                nav = load_nav(configs, str(nav_name))
                r.ok("导航配置", p.name)
            except Exception as exc:
                r.fail("导航配置", f"{type(exc).__name__}: {exc}", "检查 extends 链")
            if nav:
                check_nav_schema(r, nav, p.name)
                if not sim:
                    check_real_recommended(r, nav)

    # 地图与地点
    if nav:
        m = dict(nav.get("map") or {})
        if not sim:
            pgm = m.get("pgm")
            mp = configs / str(pgm) if pgm else None
            if not pgm or mp is None or not mp.is_file():
                r.fail(
                    "地图",
                    f"真机需要 SLAM 地图（map.pgm = {pgm!r}，文件不存在）",
                    "python tools/map_site.py record … && python tools/map_site.py build …",
                )
            else:
                r.ok("地图", str(pgm))
        else:
            r.ok("地图", "仿真：由场景几何生成")
        places = dict(nav.get("places") or {})
        if "home" not in places:
            r.fail("命名地点", "缺少 home", "python tools/map_site.py places …")
        elif not sim and _is_template_places(places):
            r.fail(
                "命名地点",
                "地点仍是模板占位值（home 在 (0,0)、table 在 (2,1)…）",
                "把机器人开到每个地点：python tools/map_site.py places --experiment <实验> --nav <导航配置>",
            )
        else:
            r.ok("命名地点", f"{len(places)} 个：{', '.join(places)}")

        # 感知
        per = dict(nav.get("perception") or {})
        cat = configs / "perception" / f"{per.get('catalog', 'living_room_objects')}.yaml"
        if cat.is_file():
            r.ok("物体原型库", cat.name)
        elif generalist:
            r.warn(
                "物体原型库",
                f"{cat.name} 不存在：通用模式仍能按颜色 / 大小指代，但已知物体没有名字",
                "python tools/register_objects.py --real",
            )
        else:
            r.fail(
                "物体原型库",
                f"{cat.name} 不存在（默认模式必须）",
                "python tools/register_objects.py --real",
            )
        if not sim:
            if per.get("color_correction"):
                r.ok("颜色标定", "已配置 perception.color_correction")
            else:
                r.warn(
                    "颜色标定",
                    "未标定：真实灯光下颜色（红 / 橙 / 黄）可能判错",
                    "把白色或灰色卡片放在台面上拍一帧，用 emb_mapping.color_calibration.fit_white_balance 生成",
                )
        if generalist:
            check_world(r, nav, configs)

    # 标定（真机）
    if not sim:
        calib = configs / "calib"
        ext = (
            sorted(p for p in calib.glob("*_extrinsics.yaml") if "example" not in p.name)
            if calib.is_dir()
            else []
        )
        if not ext:
            r.fail(
                "外参标定",
                "configs/calib/ 下没有 *_extrinsics.yaml（只有模板）",
                "python tools/calibrate_robot.py camera … && python tools/calibrate_robot.py arm-base …",
            )
        else:
            r.ok("外参标定", ", ".join(p.name for p in ext))
        arms = dict(robot.get("arms") or {})
        for name, a in arms.items():
            if str(a.get("type", "")) != "so101":
                continue
            # ADR-0029：舵机标定文件、零位 / 符号、限位、力矩换算、安全链限位逐项检查（与 calibrate_so101.py check 同一逻辑）
            from emb_hal.so101_calibration import calibration_status

            sname = dict(robot.get("safety") or {}).get(name)
            sf = configs / "safety" / f"{sname}.json" if sname else None
            sdoc = json.loads(sf.read_text(encoding="utf-8")) if sf and sf.is_file() else None
            for it in calibration_status(name, a, sdoc):
                if it.ok:
                    r.ok(f"SO-101 {it.name}（{name}）", it.detail)
                else:
                    r.fail(f"SO-101 {it.name}（{name}）", it.detail, it.fix)

    # 安全
    safety = dict(robot.get("safety") or {})
    for arm in dict(robot.get("arms") or {}):
        name = safety.get(arm)
        f = configs / "safety" / f"{name}.json" if name else None
        if f is None or not f.is_file():
            r.fail(
                f"安全配置（{arm}）",
                f"没有找到 {name!r}",
                "在 configs/safety/ 下提供关节限位 / 速度限制 JSON",
            )
        else:
            r.ok(f"安全配置（{arm}）", f.name)
    bs = robot.get("base_safety")
    if bs:
        f = configs / "safety" / f"{bs}.json"
        if not f.is_file():
            r.fail("底盘安全", f"{f.name} 不存在")
        else:
            d = json.loads(f.read_text(encoding="utf-8"))
            if not sim and not d.get("require_battery", False):
                r.warn(
                    "底盘安全",
                    "真机建议 require_battery: true（没有电压数据视为不安全）",
                    f"修改 {f.name}",
                )
            else:
                r.ok("底盘安全", f.name)
    else:
        r.fail("底盘安全", "机器人配置没有 base_safety") if robot.get("base") else r.ok(
            "底盘安全", "无底盘"
        )

    # 新增设备 / 外参来源 / 楼宇网关（集成待办 P5-2）
    if not sim:
        check_devices(r, robot, configs)
    check_building(r, cfg)

    # 驱动依赖（真机）
    if not sim:
        need = {
            "serial": "pyserial（底盘串口）",
            "rplidar": "rplidar（激光）",
            "pyrealsense2": "pyrealsense2（相机）",
            "lerobot": "lerobot（SO-101）",
        }
        for mod, what in need.items():
            if importlib.util.find_spec(mod) is None:
                r.fail("驱动依赖", f"缺 {what}", "uv sync --all-packages --extra robot")
            else:
                r.ok("驱动依赖", what)
    return r


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", "-e", required=True)
    ap.add_argument("--generalist", action="store_true", help="同时检查通用模式需要的台面与词表")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true", help="迭代 v25：警告也阻塞（发版 / 出厂门禁）")
    ap.add_argument(
        "--allow", default="", help="严格模式下豁免的检查名，逗号分隔（例如 IMU,颜色标定）"
    )
    a = ap.parse_args(argv)
    r = run(a.experiment, a.generalist)
    r.strict = bool(a.strict)
    r.allow = frozenset(x.strip() for x in a.allow.split(",") if x.strip())
    if a.json:
        print(
            json.dumps(
                {
                    "ok": not r.blocking,
                    "strict": r.strict,
                    "items": [{**asdict(c), "waived": r.waived(c)} for c in r.items],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"上机就绪检查：{a.experiment}{'（通用模式）' if a.generalist else ''}\n")
        print(r.render())
    return 0 if not r.blocking else 1


if __name__ == "__main__":
    raise SystemExit(main())
