"""整机平台抽象（ADR-0022）：智能体需要的"机器人本体知识"从哪里来——仿真和真机只在这里不同。

| 需要什么 | `SimPlatform`（MuJoCo） | `RealPlatform`（实体机器人） |
|---|---|---|
| 占据栅格地图 | 场景静态几何投影（"完美建图"） | SLAM 导出的 PGM + YAML（`OccupancyGrid.from_pgm`） |
| 外参（底盘 → 臂基座 / 相机） | MJCF 中读一次 | `configs/calib/<robot>_extrinsics.yaml`（`tools/calibrate_robot.py`） |
| 运动学链 / 夹爪 | 场景配置 | 机器人配置 `arms.<name>.chain` / `gripper` |
| 激光雷达 | `robot.lidar`（MujocoLidar） | `robot.lidar`（RPLidar） |
| 电池 | `robot.battery`（仿真电池） | `robot.battery`（下位机上报 / BMS） |
| 真值（仅评测） | 物体位姿、底盘真值 | 无 |
| 行人 / 场景扰动 | 有 | 无（真实世界自带） |

智能体（`emb_apps.humanoid.build_agent`）只依赖本模块的 `Platform` 接口，不再直接读仿真。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from emb_core.errors import ConfigError
from emb_core.gripper import GripperSpec
from emb_core.kinematics import KinematicChain
from emb_mapping.occupancy import Box2D, OccupancyGrid


@dataclass
class Platform:
    """智能体组装所需的本体信息。"""

    kind: str  # "sim" | "real"
    grid: OccupancyGrid
    extrinsics: dict[str, np.ndarray]  # 帧名 → T_chassis_frame（4×4）；键：各臂名、相机名
    chain: KinematicChain
    gripper: GripperSpec
    lidar: Any
    battery: Any = None
    camera_frame: str = "head_cam"
    scene: Any = None  # 仿真场景（仅 sim；评测判定、感知替身、行人用）
    closers: list[Any] = field(default_factory=list)

    @property
    def is_sim(self) -> bool:
        return self.kind == "sim"


# ---------------------------------------------------------------- 外参文件


def pose_to_matrix(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    """xyz（米）+ rpy（弧度，ZYX 外旋 = 先绕 x 转 roll，再 y，再 z）→ 4×4。"""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    R = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [float(v) for v in xyz]
    return T


def load_extrinsics(path: str | Path) -> dict[str, np.ndarray]:
    """外参文件格式::

    schema_version: 1
    frames:
      left:      {xyz_m: [0.10, 0.16, 0.84], rpy_rad: [0, 0, 0]}      # 底盘 → 左臂基座
      right:     {xyz_m: [0.10, -0.16, 0.84], rpy_rad: [0, 0, 0]}
      head_cam:  {matrix: [[...4×4...]]}                             # 底盘 → 相机光学系（x 右、y 下、z 前）
    calibration: {method: handeye, date: 2026-10-01, rms_px: 0.4}    # 记录来源，写进自检报告
    """
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"外参文件不存在：{p}（先运行 tools/calibrate.py extrinsics）")
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if int(d.get("schema_version", 0)) != 1:
        raise ConfigError(f"外参文件 schema_version 应为 1：{p}")
    out: dict[str, np.ndarray] = {}
    for name, spec in dict(d.get("frames") or {}).items():
        if "matrix" in spec:
            T = np.asarray(spec["matrix"], dtype=np.float64)
            if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]):
                raise ConfigError(f"外参 {name} 的 matrix 不是合法 4×4 齐次矩阵")
            R = T[:3, :3]
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-4):
                raise ConfigError(f"外参 {name} 的旋转不正交")
            out[str(name)] = T
        else:
            out[str(name)] = pose_to_matrix(spec["xyz_m"], spec.get("rpy_rad", [0, 0, 0]))
    return out


def extrinsics_from_urdf(
    config_root: Path, cfg: Mapping[str, Any], frames: Sequence[str]
) -> dict[str, np.ndarray]:
    """`robot.urdf: {file: robot/robot.urdf, base_link: base_link, frames: {left: left_arm_base, head_cam: cam_optical}}`
    → 帧名 → T_chassis_frame（4×4）。每个帧与底盘之间必须全是固定关节（臂基座、相机安装）。"""
    from emb_core.urdf import UrdfModel

    f = Path(str(cfg["file"]))
    model = UrdfModel.from_file(f if f.is_absolute() else config_root / f)
    base = str(cfg.get("base_link", model.root))
    mapping = dict(cfg.get("frames") or {})
    out: dict[str, np.ndarray] = {}
    for name in frames:
        link = str(mapping.get(name, name))
        T = model.fixed_transform(base, link)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = T.rotation, T.translation_m
        out[name] = M
    return out


def save_extrinsics(
    path: str | Path, frames: Mapping[str, np.ndarray], meta: Mapping[str, Any] | None = None
) -> None:
    doc = {
        "schema_version": 1,
        "frames": {
            k: {"matrix": [[round(float(x), 7) for x in row] for row in np.asarray(v)]}
            for k, v in frames.items()
        },
        "calibration": dict(meta or {}),
    }
    Path(path).write_text(
        yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


# ---------------------------------------------------------------- 仿真平台


def sim_platform(session: Any, nav_cfg: Mapping[str, Any], config_root: Path) -> Platform:
    scene = session.extras.get("scene")
    if scene is None:
        raise ConfigError("仿真平台需要 MuJoCo 场景")
    map_cfg = nav_cfg["map"]
    rects = scene.static_footprints(map_cfg.get("z_band_m", [0.03, 1.6]))
    grid = OccupancyGrid.from_boxes(
        [Box2D(*r) for r in rects], map_cfg["bounds_xy_m"], float(map_cfg.get("resolution_m", 0.05))
    )
    T_w_ch = np.asarray(scene.T_world_base("__chassis__"))
    inv = np.linalg.inv(T_w_ch)
    cam = str(dict(nav_cfg.get("perception", {})).get("camera_frame", "head_cam"))
    ext = {a: inv @ np.asarray(scene.T_world_base(a)) for a in session.robot.arms}
    ext[cam] = inv @ np.asarray(scene.T_world_camera(cam))
    chain = (
        scene.chain
        if isinstance(scene.chain, KinematicChain)
        else KinematicChain.from_yaml(config_root / "robot" / "chains" / "sim_so101.yaml")
    )
    gripper = (
        scene.gripper
        if isinstance(scene.gripper, GripperSpec)
        else GripperSpec("gripper", 1.0, 0.0)
    )
    lidar = getattr(session.robot, "lidar", None)
    if lidar is None:
        # 兼容旧机器人配置（没有 robot.lidar）：按导航配置在同一个模型上创建
        from emb_hal.mujoco import MujocoLidar

        arm0 = next(iter(session.robot.arms.values()))
        lidar = MujocoLidar(str(arm0._path), clock=session.clock, **dict(nav_cfg.get("lidar", {})))
        lidar._cache = arm0._cache
        lidar.connect()
    return Platform(
        "sim", grid, ext, chain, gripper, lidar, getattr(session.robot, "battery", None), cam, scene
    )


# ---------------------------------------------------------------- 真机平台


def real_platform(session: Any, nav_cfg: Mapping[str, Any], config_root: Path) -> Platform:
    map_cfg = dict(nav_cfg["map"])
    src = map_cfg.get("pgm")
    if not src:
        raise ConfigError(
            "真机需要 SLAM 地图：nav.map.pgm（ROS map_server YAML 路径，由 emb map 建图导出）"
        )
    grid = OccupancyGrid.from_pgm(config_root / src if not Path(src).is_absolute() else Path(src))
    robot_cfg = dict(session.cfg["robot"])
    ext_name = robot_cfg.get("extrinsics")
    cam = str(dict(nav_cfg.get("perception", {})).get("camera_frame", "head_cam"))
    urdf_cfg = robot_cfg.get("urdf")
    if urdf_cfg:
        # 平台缺口 G1 落地：外参来自整机 URDF 的固定关节（标定文件存在时以标定为准，逐帧覆盖）
        ext = extrinsics_from_urdf(config_root, dict(urdf_cfg), [*session.robot.arms, cam])
        if ext_name:
            ext.update(load_extrinsics(config_root / "calib" / str(ext_name)))
    elif not ext_name:
        raise ConfigError(
            "真机需要外参：robot.extrinsics（configs/calib/ 下的文件名）或 robot.urdf"
        )
    else:
        ext = load_extrinsics(config_root / "calib" / str(ext_name))
    missing = [f for f in [*session.robot.arms, cam] if f not in ext]
    if missing:
        raise ConfigError(f"外参文件缺少帧 {missing}")
    arm_cfg = next(iter(dict(robot_cfg["arms"]).values()))
    chain_ref = arm_cfg.get("chain", "so101_arm")
    chain = (
        KinematicChain.from_dict(chain_ref)
        if isinstance(chain_ref, Mapping)
        else KinematicChain.from_yaml(config_root / "robot" / "chains" / f"{chain_ref}.yaml")
    )
    gripper = GripperSpec.from_dict(
        arm_cfg.get("gripper") or {"joint": "gripper", "open_rad": 1.0, "closed_rad": 0.0}
    )
    lidar = getattr(session.robot, "lidar", None)
    if lidar is None:
        raise ConfigError("真机导航需要激光雷达：robot.lidar")
    return Platform(
        "real", grid, ext, chain, gripper, lidar, getattr(session.robot, "battery", None), cam, None
    )


def make_platform(session: Any, nav_cfg: Mapping[str, Any], config_root: Path) -> Platform:
    return (
        sim_platform(session, nav_cfg, config_root)
        if session.extras.get("scene") is not None
        else real_platform(session, nav_cfg, config_root)
    )
