"""MuJoCo 物理仿真适配器：一个 MJCF 模型提供机械臂和相机。

**状态：已验证**（MuJoCo 3.3.7，EGL 离屏渲染；契约测试见 `tests/test_hal_mujoco.py`）。

- 同一个 MJCF 文件、同一个 `MjData` 被同一次组装中的多个设备共享（机械臂 + 若干相机）。
  共享缓存 `SimCache` 放在 `BuildContext.extras` 中，按模型路径索引；会话结束即释放，
  不同会话（不同时钟）不会串用同一个物理状态。
- 物理时间与 `SimClock` 同步：读写时把 `data.time` 推进到时钟当前时刻。
- 位置执行器（`<position>`）直接接收目标位置；关节与执行器按名称对应。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.clock import Clock, SimClock
from emb_core.errors import ConfigError, DeviceNotConnectedError, ValidationError
from emb_core.geometry import matrix_to_quat, quat_to_matrix
from emb_core.gripper import GripperSpec
from emb_core.interfaces import Detection
from emb_core.kinematics import KinematicChain
from emb_core.registry import BuildContext
from emb_core.types import (
    BaseState,
    BaseVelocity,
    CameraFrame,
    CameraIntrinsics,
    JointCommand,
    JointState,
    Pose2D,
)

try:
    import mujoco
except ImportError as exc:  # 注册表按需导入本模块；未安装时给出明确提示
    raise ImportError("需要安装 MuJoCo：uv sync --extra mujoco") from exc


@dataclass
class _Sim:
    """共享的 MuJoCo 模型与数据。

    **线程安全**：MuJoCo 的 MjData 不能被多个线程同时读写（常驻服务中健康监控线程与任务线程会同时访问设备）。
    所有设备的读写都在 `lock`（可重入）内进行；`step_to_now` 自己加锁。
    """

    model: Any
    data: Any
    clock: Clock
    # 每个物理步之前调用（底盘把机体系速度指令换算到世界系、处理指令超时）
    pre_step: list[Any] = field(default_factory=list)
    lock: Any = field(default_factory=lambda: __import__("threading").RLock())

    def step_to_now(self) -> float:
        with self.lock:
            target = self.clock.now_s()
            while self.data.time < target - 1e-12:
                for hook in list(self.pre_step):
                    hook(self.data)
                mujoco.mj_step(self.model, self.data)
            return target


@dataclass
class SimCache:
    """一次组装内共享的 MuJoCo 模型 / 数据 / 场景（按模型绝对路径索引）。"""

    sims: dict[str, _Sim]
    scenes: dict[str, MujocoScene]


_CACHE_KEY = "_mujoco_cache"


def _locked(method: Any) -> Any:
    """设备方法装饰器：在所属 `_Sim.lock` 内执行（找不到 sim 时直接执行，由方法本身报未连接）。"""
    import functools

    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        sim = getattr(self, "_sim", None)
        if sim is None:
            scene = getattr(self, "_scene", None)
            sim = getattr(scene, "_sim", None) if scene is not None else None
        if sim is None or not hasattr(sim, "lock"):
            return method(self, *args, **kwargs)
        with sim.lock:
            return method(self, *args, **kwargs)

    return wrapper


class _ThreadRenderer:
    """每个线程一个 `mujoco.Renderer`（EGL / GLFW 上下文绑定创建它的线程；常驻服务里任务在工作线程执行）。

    `get()` 返回当前线程的渲染器（首次调用时创建，`setup` 回调用于开启分割渲染等）；`close()` 释放当前线程的。
    其他线程创建的渲染器在进程退出时由操作系统回收（跨线程 close 会报 EGL_BAD_ACCESS）。
    """

    def __init__(self, model: Any, height: int, width: int, setup: Any = None) -> None:
        import threading

        self._model, self._h, self._w, self._setup = model, int(height), int(width), setup
        self._local = threading.local()

    def get(self) -> Any:
        r = getattr(self._local, "r", None)
        if r is None:
            r = mujoco.Renderer(self._model, height=self._h, width=self._w)
            if self._setup is not None:
                self._setup(r)
            self._local.r = r
        return r

    def close(self) -> None:
        r = getattr(self._local, "r", None)
        if r is not None:
            try:
                r.close()
            except Exception:  # 上下文已失效时忽略
                pass
            self._local.r = None


def cache_from(ctx: BuildContext | None) -> SimCache:
    """取本次组装的共享缓存；没有 ctx（直接构造设备、测试）时每个设备独立。"""
    if ctx is None:
        return SimCache({}, {})
    cache = ctx.extras.get(_CACHE_KEY)
    if not isinstance(cache, SimCache):
        cache = SimCache({}, {})
        ctx.extras[_CACHE_KEY] = cache
    return cache


class MujocoScene:
    """MuJoCo 场景的特权接口（实现 `emb_core.interfaces.SimScene`，ADR-0016）。

    - 物体是带 `<freejoint>` 的 body，名称来自配置 `objects`。
    - `reset(seed)`：恢复 keyframe（或初始 qpos），再按域随机化配置扰动：
      物体水平位置（`spawn_jitter_m`）、光源强度（`light_jitter`）、物体摩擦系数（`friction_range`）。
    """

    def __init__(
        self,
        sim: _Sim,
        objects: Sequence[str],
        base_body: str | None = None,
        base_bodies: dict[str, str] | None = None,
        keyframe: str | None = None,
        spawn_jitter_m: float = 0.0,
        light_jitter: float = 0.0,
        friction_range: Sequence[float] | None = None,
        chain: Any = None,
        gripper: Any = None,
    ) -> None:
        # 脚本专家需要的运动学链与夹爪约定（与 KinematicScene 同名属性，专家代码两种场景通用）
        self.chain = chain
        self.gripper = gripper
        self._sim = sim
        m = sim.model
        self._objects = tuple(objects)
        self._qpos_adr: dict[str, int] = {}
        self._qvel_adr: dict[str, int] = {}
        self._geoms: dict[str, list[int]] = {}
        for name in self._objects:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise ConfigError(f"MJCF 中找不到物体 body {name!r}")
            jid = int(m.body_jntadr[bid])
            if jid < 0 or int(m.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
                raise ConfigError(f"物体 {name!r} 需要 <freejoint>")
            self._qpos_adr[name] = int(m.jnt_qposadr[jid])
            self._qvel_adr[name] = int(m.jnt_dofadr[jid])
            self._geoms[name] = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid]
        self._base_bid = (
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, base_body) if base_body else 0
        )
        # 多臂（双臂人形）：每个机械臂各自的基座 body
        self._arm_bids: dict[str, int] = {}
        for arm, body in (base_bodies or {}).items():
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
            if bid < 0:
                raise ConfigError(f"MJCF 中找不到机械臂 {arm} 的基座 body {body!r}")
            self._arm_bids[arm] = bid
        self._key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, keyframe) if keyframe else -1
        self._jitter = float(spawn_jitter_m)
        self._light_jitter = float(light_jitter)
        self._friction = (
            None if friction_range is None else (float(friction_range[0]), float(friction_range[1]))
        )
        self._light0 = np.array(m.light_diffuse).copy()
        self._friction0 = np.array(m.geom_friction).copy()
        self._qpos0 = np.array(sim.data.qpos).copy()

    @property
    def object_names(self) -> tuple[str, ...]:
        return self._objects

    @_locked
    def object_pose(self, name: str) -> np.ndarray:
        self._sim.step_to_now()
        a = self._qpos_adr[name]
        q = self._sim.data.qpos[a : a + 7]
        T = np.eye(4)
        T[:3, 3] = q[:3]
        w, x, y, z = q[3:7]  # MuJoCo 四元数顺序 (w, x, y, z)
        T[:3, :3] = quat_to_matrix([x, y, z, w])
        return T

    @_locked
    def set_object_pose(self, name: str, T_world_obj: np.ndarray) -> None:
        a, v = self._qpos_adr[name], self._qvel_adr[name]
        T = np.asarray(T_world_obj, dtype=np.float64)
        x, y, z, w = matrix_to_quat(T[:3, :3])
        d = self._sim.data
        d.qpos[a : a + 3] = T[:3, 3]
        d.qpos[a + 3 : a + 7] = [w, x, y, z]
        d.qvel[v : v + 6] = 0.0
        mujoco.mj_forward(self._sim.model, d)

    @_locked
    def reset(self, seed: int | None = None) -> None:
        m, d = self._sim.model, self._sim.data
        t = d.time
        if self._key >= 0:
            mujoco.mj_resetDataKeyframe(m, d, self._key)
        else:
            mujoco.mj_resetData(m, d)
            d.qpos[:] = self._qpos0
        d.time = t  # 物理时间跟随时钟，复位不回拨
        m.light_diffuse[:] = self._light0
        m.geom_friction[:] = self._friction0
        if seed is not None:
            rng = np.random.default_rng(seed)
            for name in self._objects:
                a = self._qpos_adr[name]
                if self._jitter > 0:
                    d.qpos[a : a + 2] += rng.uniform(-self._jitter, self._jitter, size=2)
                if self._friction is not None:
                    for g in self._geoms[name]:
                        m.geom_friction[g, 0] = rng.uniform(*self._friction)
            if self._light_jitter > 0 and m.nlight > 0:
                scale = rng.uniform(
                    1.0 - self._light_jitter, 1.0 + self._light_jitter, size=(m.nlight, 1)
                )
                m.light_diffuse[:] = np.clip(self._light0 * scale, 0.0, 1.0)
        mujoco.mj_forward(m, d)

    @_locked
    def T_world_base(self, arm: str) -> np.ndarray:
        self._sim.step_to_now()
        d = self._sim.data
        bid = self._arm_bids.get(
            arm, self._base_bid
        )  # 未知名字（如 "__chassis__"）返回底盘基座 body
        T = np.eye(4)
        T[:3, :3] = np.asarray(d.xmat[bid]).reshape(3, 3)
        T[:3, 3] = d.xpos[bid]
        return T

    @_locked
    def T_world_camera(self, camera: str) -> np.ndarray:
        """命名相机在世界系的位姿，光学坐标系约定（x 右、y 下、z 前；MuJoCo 相机为 x 右、y 上、看向 -z）。"""
        self._sim.step_to_now()
        m, d = self._sim.model, self._sim.data
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cid < 0:
            raise ConfigError(f"MJCF 中找不到相机 {camera!r}")
        T = np.eye(4)
        T[:3, :3] = np.asarray(d.cam_xmat[cid]).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = d.cam_xpos[cid]
        return T

    @_locked
    def static_footprints(
        self, z_band_m: Sequence[float]
    ) -> list[tuple[float, float, float, float, float]]:
        """世界 body 下参与碰撞的静态 geom 在高度带内的平面包围矩形 (cx, cy, hx, hy, yaw)（导航建图用）。"""
        m, d = self._sim.model, self._sim.data
        mujoco.mj_forward(m, d)
        z0, z1 = float(z_band_m[0]), float(z_band_m[1])
        out: list[tuple[float, float, float, float, float]] = []
        G = mujoco.mjtGeom
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != 0:
                continue
            if int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0:
                continue
            t = int(m.geom_type[g])
            size = np.asarray(m.geom_size[g])
            if t == int(G.mjGEOM_BOX):
                local = size
            elif t == int(G.mjGEOM_CYLINDER):
                local = np.array([size[0], size[0], size[1]])
            elif t == int(G.mjGEOM_SPHERE):
                local = np.array([size[0]] * 3)
            elif t == int(G.mjGEOM_ELLIPSOID):
                local = size
            else:
                continue  # 地面平面等
            pos = d.geom_xpos[g]
            R = np.asarray(d.geom_xmat[g]).reshape(3, 3)
            half = np.abs(R) @ local
            if pos[2] + half[2] < z0 or pos[2] - half[2] > z1:
                continue
            if abs(R[2, 2]) > 0.999:  # 竖直：局部尺寸 + 偏航
                out.append(
                    (
                        float(pos[0]),
                        float(pos[1]),
                        float(local[0]),
                        float(local[1]),
                        math.atan2(R[1, 0], R[0, 0]),
                    )
                )
            else:  # 倾斜：世界轴对齐包围盒
                out.append((float(pos[0]), float(pos[1]), float(half[0]), float(half[1]), 0.0))
        return out

    def object_geoms(self, name: str) -> list[int]:
        """物体的全部 geom id（感知替身按分割图找物体用）。"""
        return list(self._geoms[name])

    @property
    def sim(self) -> _Sim:
        return self._sim


def get_scene(model_path: Path, clock: Clock, cfg: dict[str, Any], cache: SimCache) -> MujocoScene:
    """同一次组装中同一个 MJCF 只建一个场景对象（多个设备共享）。"""
    key = str(model_path.resolve())
    if key not in cache.scenes:
        cache.scenes[key] = MujocoScene(_get_sim(model_path, clock, cache), **cfg)
    return cache.scenes[key]


def camera_intrinsics(model: Any, camera: str, width: int, height: int) -> CameraIntrinsics:
    """由 MJCF 相机的竖直视场角 `fovy` 计算针孔内参（MuJoCo 相机无畸变，主点在图像中心）。"""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cid < 0:
        raise ConfigError(f"MJCF 中找不到相机 {camera!r}")
    fovy = math.radians(float(model.cam_fovy[cid]))
    f = 0.5 * height / math.tan(0.5 * fovy)
    return CameraIntrinsics(width, height, f, f, width / 2.0, height / 2.0)


def _get_sim(model_path: Path, clock: Clock, cache: SimCache) -> _Sim:
    key = str(model_path.resolve())
    if key not in cache.sims:
        if not model_path.is_file():
            raise ConfigError(f"MJCF 文件不存在：{model_path}")
        if not isinstance(clock, SimClock):
            raise ConfigError("MuJoCo 适配器需要 SimClock（物理时间由时钟驱动）")
        model = mujoco.MjModel.from_xml_path(str(model_path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        cache.sims[key] = _Sim(model, data, clock)
    sim = cache.sims[key]
    if sim.clock is not clock:
        raise ConfigError("同一个 MJCF 的设备必须使用同一个时钟")
    return sim


class MujocoArm:
    """MJCF 中的一组关节 + 同名位置执行器。"""

    def __init__(
        self,
        model_path: str,
        joint_names: Sequence[str],
        actuator_names: Sequence[str] | None = None,
        name: str = "main",
        scene: dict[str, Any] | None = None,
        joint_prefix: str = "",
        clock: Clock | None = None,
    ) -> None:
        self.name = name
        self._path = Path(model_path)
        self._scene_cfg = scene
        self.scene: MujocoScene | None = None
        self._cache = SimCache({}, {})
        # 对外关节名不带前缀（与单臂配置、安全配置、运动学链一致），MJCF 中为 `<前缀><关节名>`（双臂模型）
        self._names = tuple(joint_names)
        self._prefix = str(joint_prefix)
        self._actuators = tuple(actuator_names or joint_names)
        self._clock = clock or SimClock()
        self._sim: _Sim | None = None
        self._qpos_idx: list[int] = []
        self._dof_idx: list[int] = []
        self._act_idx: list[int] = []

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> MujocoArm:
        params = dict(cfg)
        params["model_path"] = str(ctx.resolve_path(params["model_path"]))
        arm = cls(clock=ctx.clock, **params)
        arm._cache = cache_from(ctx)
        arm.attach_scene(ctx.config_root)
        return arm

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._names

    @property
    def is_connected(self) -> bool:
        return self._sim is not None

    def connect(self) -> None:
        if self._sim is not None:
            return
        sim = _get_sim(self._path, self._clock, self._cache)
        m = sim.model
        try:
            jids = [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, self._prefix + j)
                for j in self._names
            ]
            aids = [
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, self._prefix + a)
                for a in self._actuators
            ]
        except Exception as exc:
            raise ConfigError(f"MJCF 中查找关节 / 执行器失败：{exc}") from exc
        if min(jids + aids) < 0:
            raise ConfigError(f"MJCF 中找不到关节 {self._names} 或执行器 {self._actuators}")
        self._qpos_idx = [int(m.jnt_qposadr[j]) for j in jids]
        self._dof_idx = [int(m.jnt_dofadr[j]) for j in jids]
        self._act_idx = aids
        self._sim = sim

    def attach_scene(self, config_root: Path | None = None) -> MujocoScene | None:
        """按配置创建（或取共享的）场景。在组装阶段调用，不需要先 connect。

        场景配置中的 `chain`（运动学链名或内联字典）与 `gripper`（{joint, open_rad, closed_rad}）
        转换为对象后交给场景，供脚本专家使用。
        """
        if self._scene_cfg is None or self.scene is not None:
            return self.scene
        cfg = dict(self._scene_cfg)
        chain_ref = cfg.pop("chain", None)
        if isinstance(chain_ref, dict):
            cfg["chain"] = KinematicChain.from_dict(chain_ref)
        elif isinstance(chain_ref, str):
            root = config_root or Path("configs")
            cfg["chain"] = KinematicChain.from_yaml(root / "robot" / "chains" / f"{chain_ref}.yaml")
        if cfg.get("gripper") is not None:
            cfg["gripper"] = GripperSpec.from_dict(cfg["gripper"])
        self.scene = get_scene(self._path, self._clock, cfg, self._cache)
        return self.scene

    def disconnect(self) -> None:
        self._sim = None

    def _require(self) -> _Sim:
        if self._sim is None:
            raise DeviceNotConnectedError(f"MuJoCo 机械臂 {self.name} 未连接")
        return self._sim

    @_locked
    def read_state(self) -> JointState:
        sim = self._require()
        stamp = sim.step_to_now()
        d = sim.data
        return JointState(
            names=self._names,
            position_rad=np.array([d.qpos[i] for i in self._qpos_idx]),
            velocity_rad_s=np.array([d.qvel[i] for i in self._dof_idx]),
            effort_nm=np.array([d.actuator_force[i] for i in self._act_idx]),
            stamp_s=stamp,
        )

    @_locked
    def send_command(self, cmd: JointCommand) -> None:
        sim = self._require()
        if cmd.num_joints != len(self._names):
            raise ValidationError(f"关节数 {len(self._names)} 与指令维度 {cmd.num_joints} 不一致")
        sim.step_to_now()
        target = (
            np.array([sim.data.qpos[i] for i in self._qpos_idx]) if cmd.hold else cmd.position_rad
        )
        for i, value in zip(self._act_idx, target, strict=True):
            sim.data.ctrl[i] = float(value)

    @_locked
    def set_position(self, q_rad: Sequence[float]) -> None:
        """直接设置关节位置并把执行器目标设为同一位置（episode 复位用）。"""
        sim = self._require()
        q = np.asarray(q_rad, dtype=np.float64).reshape(-1)
        if q.shape[0] != len(self._names):
            raise ValidationError(f"关节数 {len(self._names)} 与 q_rad 维度 {q.shape[0]} 不一致")
        for qi, di, ai, v in zip(self._qpos_idx, self._dof_idx, self._act_idx, q, strict=True):
            sim.data.qpos[qi] = float(v)
            sim.data.qvel[di] = 0.0
            sim.data.ctrl[ai] = float(v)
        mujoco.mj_forward(sim.model, sim.data)


class MujocoCamera:
    """MJCF 中的命名相机，离屏渲染 RGB（可选深度）。"""

    def __init__(
        self,
        model_path: str,
        camera: str,
        width: int = 640,
        height: int = 480,
        with_depth: bool = False,
        name: str = "camera",
        clock: Clock | None = None,
    ) -> None:
        self.name = name
        self._path = Path(model_path)
        self._camera = camera
        self._w, self._h = int(width), int(height)
        self._depth = bool(with_depth)
        self._clock = clock or SimClock()
        self._sim: _Sim | None = None
        self._renderer: Any = None
        self.intrinsics: CameraIntrinsics | None = None
        self._cache = SimCache({}, {})

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> MujocoCamera:
        params = dict(cfg)
        params["model_path"] = str(ctx.resolve_path(params["model_path"]))
        cam = cls(clock=ctx.clock, **params)
        cam._cache = cache_from(ctx)
        return cam

    @property
    def is_connected(self) -> bool:
        return self._sim is not None

    def connect(self) -> None:
        if self._sim is None:
            self._sim = _get_sim(self._path, self._clock, self._cache)
            self._renderer = _ThreadRenderer(self._sim.model, self._h, self._w)
            self.intrinsics = camera_intrinsics(self._sim.model, self._camera, self._w, self._h)

    def disconnect(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = None
        self._sim = None

    @_locked
    def read(self) -> CameraFrame:
        if self._sim is None or self._renderer is None:
            raise DeviceNotConnectedError(f"MuJoCo 相机 {self.name} 未连接")
        stamp = self._sim.step_to_now()
        rend = self._renderer.get()
        rend.update_scene(self._sim.data, camera=self._camera)
        color = rend.render()
        depth = None
        if self._depth:
            rend.enable_depth_rendering()
            rend.update_scene(self._sim.data, camera=self._camera)
            depth = rend.render().astype(np.float32)
            rend.disable_depth_rendering()
        return CameraFrame(
            color=color,
            stamp_s=stamp,
            frame_id=self.name,
            depth_m=depth,
            intrinsics=self.intrinsics,
        )


class MujocoBase:
    """MJCF 中的全向底盘（`base_x` / `base_y` / `base_yaw` 三个关节 + 同名速度执行器，ADR-0020）。

    实现 `emb_core.interfaces.Base`：
    - `send_velocity` 接收**机体系**速度（vx 向前、vy 向左、wz），每个物理步按当前偏航换算为世界系
      关节速度目标，等效于全向轮底盘的底层速度控制；
    - 指令超过 `command_timeout_s` 没有更新自动停车（接口要求）；速度按 `max_*` 限幅；
    - `read_state` 返回里程计：`odom_noise` > 0 时叠加随累计路程增长的漂移（模拟轮式里程计误差），
      真值位姿用 `true_pose()`（仅仿真，供定位评测）。
    """

    def __init__(
        self,
        model_path: str,
        name: str = "base",
        joints: Sequence[str] = ("base_x", "base_y", "base_yaw"),
        max_linear_m_s: float = 0.5,
        max_angular_rad_s: float = 1.5,
        command_timeout_s: float = 0.5,
        odom_noise: float = 0.0,
        seed: int = 0,
        clock: Clock | None = None,
    ) -> None:
        if len(joints) != 3:
            raise ConfigError("底盘需要 3 个关节：x、y、yaw")
        self.name = name
        self._path = Path(model_path)
        self._joints = tuple(joints)
        self._vmax = float(max_linear_m_s)
        self._wmax = float(max_angular_rad_s)
        self._timeout = float(command_timeout_s)
        self._odom_noise = float(odom_noise)
        self._rng = np.random.default_rng(seed)
        self._clock = clock or SimClock()
        self._cache = SimCache({}, {})
        self._sim: _Sim | None = None
        self._cmd = BaseVelocity()
        self._cmd_s = -math.inf
        self._qadr: list[int] = []
        self._dadr: list[int] = []
        self._aid: list[int] = []
        self._odom_err = np.zeros(3)
        self._last_true: np.ndarray | None = None
        # 第三轮 v2：与真机驱动一致的失效语义（RealBaseFailsafeContract）——故障锁存、需人工复位
        self.fault = ""
        self._stopped = True

    # ---------------------------------------------------------------- 失效语义（仿真故障注入 / 契约测试）

    def inject_fault(self, reason: str = "sim_fault") -> None:
        """仿真故障：立即锁存并刹停，之后 read_state / send_velocity 抛 HardwareError，直到 reset_fault()。"""
        self.fault = str(reason) or "sim_fault"
        if self._sim is not None:
            self.stop()

    def reset_fault(self) -> bool:
        """仿真故障源随时可排除，复位总是成功（真机驱动会检查故障源是否仍在）。"""
        self.fault = ""
        return True

    def disable_torque(self) -> None:
        """停止类别 0：仿真里等价于立即零速。"""
        if self._sim is not None:
            self.stop()

    def watchdog(self) -> bool:
        """指令超时停车（物理步钩子 `_apply` 已按超时零速；这里同步状态并返回是否本次触发）。"""
        if self._sim is None or self._stopped:
            return False
        if self._sim.data.time - self._cmd_s > self._timeout:
            self.stop()
            return True
        return False

    def _check_fault(self) -> None:
        if self.fault:
            from emb_core.errors import HardwareError

            raise HardwareError(
                f"MuJoCo 底盘 {self.name} 故障锁存：{self.fault}（人工复位 reset_fault）"
            )

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> MujocoBase:
        params = dict(cfg)
        params["model_path"] = str(ctx.resolve_path(params["model_path"]))
        base = cls(clock=ctx.clock, **params)
        base._cache = cache_from(ctx)
        return base

    @property
    def is_connected(self) -> bool:
        return self._sim is not None

    def connect(self) -> None:
        if self._sim is not None:
            return
        sim = _get_sim(self._path, self._clock, self._cache)
        m = sim.model
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self._joints]
        aids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in self._joints]
        if min(jids + aids) < 0:
            raise ConfigError(f"MJCF 中找不到底盘关节 / 执行器 {self._joints}")
        self._qadr = [int(m.jnt_qposadr[j]) for j in jids]
        self._dadr = [int(m.jnt_dofadr[j]) for j in jids]
        self._aid = aids
        sim.pre_step.append(self._apply)
        self._sim = sim
        self._last_true = self._true_xyyaw()

    def disconnect(self) -> None:
        if self._sim is not None:
            if self._apply in self._sim.pre_step:
                self._sim.pre_step.remove(self._apply)
            for a in self._aid:
                self._sim.data.ctrl[a] = 0.0
        self._sim = None

    def _require(self) -> _Sim:
        if self._sim is None:
            raise DeviceNotConnectedError(f"MuJoCo 底盘 {self.name} 未连接")
        return self._sim

    def _apply(self, d: Any) -> None:
        """物理步前：机体系指令 → 世界系速度目标；超时停车。"""
        cmd = self._cmd if d.time - self._cmd_s <= self._timeout else BaseVelocity()
        yaw = float(d.qpos[self._qadr[2]])
        c, s = math.cos(yaw), math.sin(yaw)
        d.ctrl[self._aid[0]] = c * cmd.vx_m_s - s * cmd.vy_m_s
        d.ctrl[self._aid[1]] = s * cmd.vx_m_s + c * cmd.vy_m_s
        d.ctrl[self._aid[2]] = cmd.wz_rad_s

    def _true_xyyaw(self) -> np.ndarray:
        d = self._require().data
        return np.array([d.qpos[i] for i in self._qadr], dtype=np.float64)

    @_locked
    def true_pose(self) -> Pose2D:
        """真值位姿（仅仿真）。"""
        self._require().step_to_now()
        x, y, yaw = self._true_xyyaw()
        return Pose2D(float(x), float(y), float(yaw))

    @_locked
    def read_state(self) -> BaseState:
        sim = self._require()
        self._check_fault()
        stamp = sim.step_to_now()
        d = sim.data
        true = self._true_xyyaw()
        if self._odom_noise > 0 and self._last_true is not None:
            step = true - self._last_true
            dist = float(math.hypot(step[0], step[1])) + 0.2 * abs(float(step[2]))
            self._odom_err += self._rng.normal(
                0.0, self._odom_noise * math.sqrt(dist + 1e-12), size=3
            )
        self._last_true = true
        x, y, yaw = true + self._odom_err
        yaw_t = float(true[2])
        vxw, vyw, wz = (float(d.qvel[i]) for i in self._dadr)
        c, s = math.cos(yaw_t), math.sin(yaw_t)
        vel = BaseVelocity(c * vxw + s * vyw, -s * vxw + c * vyw, wz, stamp)
        return BaseState(pose=Pose2D(float(x), float(y), float(yaw)), velocity=vel, stamp_s=stamp)

    @_locked
    def send_velocity(self, cmd: BaseVelocity) -> None:
        sim = self._require()
        self._check_fault()
        now = sim.step_to_now()
        lin = math.hypot(cmd.vx_m_s, cmd.vy_m_s)
        k = min(1.0, self._vmax / lin) if lin > 0 else 1.0
        wz = max(-self._wmax, min(self._wmax, cmd.wz_rad_s))
        self._cmd = BaseVelocity(cmd.vx_m_s * k, cmd.vy_m_s * k, wz, now)
        self._cmd_s = now
        self._stopped = False

    @_locked
    def stop(self) -> None:
        sim = self._require()
        self._cmd = BaseVelocity(stamp_s=sim.step_to_now())
        self._cmd_s = sim.data.time
        self._stopped = True
        for a in self._aid:
            sim.data.ctrl[a] = 0.0

    @_locked
    def reset_pose(self, pose: Pose2D | None = None) -> None:
        """把底盘放到给定位姿（episode 复位用），清零速度与里程计误差。"""
        sim = self._require()
        p = pose or Pose2D(0.0, 0.0, 0.0)
        d = sim.data
        for i, v in zip(self._qadr, (p.x_m, p.y_m, p.yaw_rad), strict=True):
            d.qpos[i] = v
        for i in self._dadr:
            d.qvel[i] = 0.0
        self._cmd, self._cmd_s = BaseVelocity(), -math.inf
        for a in self._aid:
            d.ctrl[a] = 0.0
        mujoco.mj_forward(sim.model, d)
        self._odom_err[:] = 0.0
        self._last_true = self._true_xyyaw()


class MujocoLidar:
    """平面激光雷达（`mj_multiRay`），装在某个 body 上。

    `read()` 返回 `(angles_rad, ranges_m)`，角度在机体系（0 = 前方，逆时针为正），无回波为 `inf`。
    射线排除安装 body 自身；机器人其他部件（手臂、躯干）高于扫描平面，不会被扫到。
    """

    def __init__(
        self,
        model_path: str,
        body: str = "chassis",
        height_m: float = 0.25,
        num_beams: int = 181,
        fov_deg: float = 270.0,
        max_range_m: float = 6.0,
        noise_m: float = 0.0,
        seed: int = 0,
        name: str = "lidar",
        clock: Clock | None = None,
    ) -> None:
        self.name = name
        self._path = Path(model_path)
        self._body = body
        self._h = float(height_m)
        half = math.radians(fov_deg) / 2.0
        n = int(num_beams)
        # 360° 时首尾两束重合，去掉一束
        self.angles_rad = np.linspace(-half, half, n, endpoint=fov_deg < 360.0)
        self.max_range_m = float(max_range_m)
        self._noise = float(noise_m)
        self._rng = np.random.default_rng(seed)
        self._clock = clock or SimClock()
        self._cache = SimCache({}, {})
        self._sim: _Sim | None = None
        self._bid = -1

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> MujocoLidar:
        params = dict(cfg)
        params["model_path"] = str(ctx.resolve_path(params["model_path"]))
        lidar = cls(clock=ctx.clock, **params)
        lidar._cache = cache_from(ctx)
        return lidar

    @property
    def is_connected(self) -> bool:
        return self._sim is not None

    def connect(self) -> None:
        if self._sim is None:
            sim = _get_sim(self._path, self._clock, self._cache)
            self._bid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, self._body)
            if self._bid < 0:
                raise ConfigError(f"MJCF 中找不到激光雷达安装 body {self._body!r}")
            self._sim = sim

    def disconnect(self) -> None:
        self._sim = None

    @_locked
    def read(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self._sim
        if sim is None:
            raise DeviceNotConnectedError(f"激光雷达 {self.name} 未连接")
        sim.step_to_now()
        m, d = sim.model, sim.data
        R = np.asarray(d.xmat[self._bid]).reshape(3, 3)
        yaw = math.atan2(R[1, 0], R[0, 0])
        a = self.angles_rad + yaw
        vec = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1).reshape(-1)
        pnt = np.array([d.xpos[self._bid][0], d.xpos[self._bid][1], self._h])
        n = self.angles_rad.shape[0]
        geomid = np.zeros(n, dtype=np.int32)
        dist = np.zeros(n, dtype=np.float64)
        # 只打 geom 组 0（参与碰撞的实体）：窗帘、装饰等只可见几何（组 1）激光会穿过 / 不稳定反射，不算障碍
        groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        args = (m, d, pnt, vec, groups, 1, self._bid, geomid, dist)
        try:
            # 新版 MuJoCo（锁定的 3.8.x）在 geomid / dist 之后多了可选输出 normal；旧版没有
            mujoco.mj_multiRay(*args, None, n, self.max_range_m)
        except TypeError:
            mujoco.mj_multiRay(*args, n, self.max_range_m)
        r = np.where((geomid >= 0) & (dist > 0), dist, np.inf)
        if self._noise > 0:
            r = np.where(np.isfinite(r), r + self._rng.normal(0.0, self._noise, size=n), r)
        return self.angles_rad.copy(), r


class MujocoObjectDetector:
    """感知替身：用 MuJoCo 分割渲染给出物体检测框（实现 `Detector` 接口，ADR-0020）。

    与真实检测器输出同一种 `Detection`（2D 框 + 类别 + 分数），下游的"检测 + 深度 → 地图坐标 → 语义地图"
    流程完全相同；以后换成 YOLO / Grounding DINO 只需替换这个组件。
    只看配置的可操作物体（`labels`：物体 body 名 → 类别名），被遮挡的部分自然不可见。
    """

    def __init__(
        self,
        scene: MujocoScene,
        camera: str,
        width: int,
        height: int,
        labels: dict[str, str] | None = None,
        min_pixels: int = 12,
    ) -> None:
        self._scene = scene
        self._sim = scene.sim  # _locked 用
        self._camera = camera
        self._w, self._h = int(width), int(height)
        self._labels = dict(labels or {n: n for n in scene.object_names})
        self._min_px = int(min_pixels)
        m = scene.sim.model
        self._geom_to_label: dict[int, str] = {}
        for obj, label in self._labels.items():
            for g in scene.object_geoms(obj):
                self._geom_to_label[g] = label
        self._renderer = _ThreadRenderer(
            m, self._h, self._w, lambda r: r.enable_segmentation_rendering()
        )

    def close(self) -> None:
        self._renderer.close()

    @_locked
    def detect(self, frame: CameraFrame) -> list[Detection]:
        """`frame` 用于尺寸检查；分割图在同一物理时刻渲染（相机帧读取后物理不前进）。"""
        if frame.color.shape[:2] != (self._h, self._w):
            raise ValidationError("检测器分辨率与相机帧不一致")
        rend = self._renderer.get()
        rend.update_scene(self._scene.sim.data, camera=self._camera)
        seg = rend.render()
        ids, types = seg[..., 0], seg[..., 1]
        geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        by_label: dict[str, np.ndarray] = {}
        for g, label in self._geom_to_label.items():
            mask = (ids == g) & (types == geom_type)
            if mask.any():
                by_label[label] = (by_label[label] | mask) if label in by_label else mask
        out: list[Detection] = []
        for label, mask in by_label.items():
            n = int(mask.sum())
            if n < self._min_px:
                continue
            ys, xs = np.nonzero(mask)
            box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            out.append(Detection(label, float(min(1.0, 0.5 + n / 400.0)), box, mask=mask))
        return out


class SimBattery:
    """电池模型（仿真）：电压随放电线性下降；底盘运动、手臂运动额外耗电；停在充电桩附近自动充电。

    `voltage()` 接到 `SafeBase` 的 `battery_reader`（低于阈值时底盘安全过滤急停），
    `soc()` 给任务层判断"该回去充电了"。真机上由 BMS 读数替代，接口相同。
    """

    def __init__(
        self,
        sim: _Sim,
        base: MujocoBase,
        capacity_wh: float = 100.0,
        idle_w: float = 20.0,
        drive_w_per_m_s: float = 60.0,
        v_full: float = 25.2,
        v_empty: float = 21.0,
        charge_w: float = 400.0,
        dock_xy_m: Sequence[float] | None = None,
        dock_radius_m: float = 0.08,
        soc0: float = 1.0,
    ) -> None:
        self._sim = sim
        self._base = base
        self.capacity_j = float(capacity_wh) * 3600.0
        self.idle_w, self.drive_w = float(idle_w), float(drive_w_per_m_s)
        self.v_full, self.v_empty = float(v_full), float(v_empty)
        self.charge_w = float(charge_w)
        self.dock_xy = None if dock_xy_m is None else (float(dock_xy_m[0]), float(dock_xy_m[1]))
        self.dock_radius = float(dock_radius_m)
        self.energy_j = self.capacity_j * float(soc0)
        self._last_t = sim.data.time
        sim.pre_step.append(self._step)

    def _step(self, d: Any) -> None:
        dt = d.time - self._last_t
        self._last_t = d.time
        if dt <= 0:
            return
        v = math.hypot(float(d.qvel[self._base._dadr[0]]), float(d.qvel[self._base._dadr[1]]))
        p = self.idle_w + self.drive_w * v
        if self.charging:
            p -= self.charge_w
        self.energy_j = min(self.capacity_j, max(0.0, self.energy_j - p * dt))

    @property
    def charging(self) -> bool:
        if self.dock_xy is None or self._base._sim is None:
            return False
        x, y, _ = self._base._true_xyyaw()
        return math.hypot(x - self.dock_xy[0], y - self.dock_xy[1]) < self.dock_radius

    def soc(self) -> float:
        return self.energy_j / self.capacity_j

    def voltage(self) -> float:
        return self.v_empty + (self.v_full - self.v_empty) * self.soc()

    def set_soc(self, soc: float) -> None:
        self.energy_j = self.capacity_j * min(1.0, max(0.0, float(soc)))


class PedestrianDriver:
    """行人（mocap body）按分段直线往返轨迹移动（仿真动态障碍）。

    `waypoints_xy_m`：途经点；`speed_m_s`：步速；`start_s`：何时出场（之前停在 park 位置）。
    机器人看到的只是激光 / 相机数据，不知道行人轨迹。
    """

    def __init__(self, sim: _Sim, body: str) -> None:
        m = sim.model
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
        if bid < 0 or int(m.body_mocapid[bid]) < 0:
            raise ConfigError(f"MJCF 中找不到 mocap 行人 {body!r}")
        self._sim = sim
        self._mid = int(m.body_mocapid[bid])
        self._park = np.array(sim.data.mocap_pos[self._mid]).copy()
        self._route: np.ndarray | None = None
        self._speed = 1.0
        self._t0 = 0.0
        self._cum: np.ndarray | None = None
        self._other: Any = None
        self._stop_d = 0.7
        self._s = 0.0  # 已走路程（停步时不增加）
        self._last_t: float | None = None
        sim.pre_step.append(self._step)

    def watch(self, other_xy: Any, stop_distance_m: float = 0.7) -> None:
        """行人会礼让：`other_xy()`（如机器人位置）在前进方向 stop_distance_m 内时原地停步（真人的行为）。"""
        self._other = other_xy
        self._stop_d = float(stop_distance_m)

    def walk(
        self,
        waypoints_xy_m: Sequence[Sequence[float]],
        speed_m_s: float = 0.8,
        start_s: float | None = None,
        loop: bool = True,
    ) -> None:
        pts = np.asarray(waypoints_xy_m, dtype=np.float64)
        if loop:
            pts = np.vstack([pts, pts[-2::-1]])  # 往返
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self._route, self._cum = pts, np.concatenate([[0.0], np.cumsum(seg)])
        self._speed = float(speed_m_s)
        self._t0 = self._sim.data.time if start_s is None else float(start_s)
        self._loop = loop
        self._s = 0.0
        self._last_t = None

    def park(self) -> None:
        self._route = None
        self._sim.data.mocap_pos[self._mid] = self._park

    def _step(self, d: Any) -> None:
        if self._route is None or d.time < self._t0:
            return
        assert self._cum is not None
        dt = 0.0 if self._last_t is None else d.time - self._last_t
        self._last_t = d.time
        total = float(self._cum[-1])
        s0 = self._s % total if self._loop else min(self._s, total)
        i0 = min(int(np.searchsorted(self._cum, s0, side="right") - 1), len(self._route) - 2)
        heading = self._route[i0 + 1] - self._route[i0]
        blocked = False
        if self._other is not None:
            rel = np.asarray(self._other(), dtype=np.float64)[:2] - np.asarray(
                d.mocap_pos[self._mid][:2]
            )
            n = float(np.linalg.norm(heading))
            # 机器人在前方很近、且挡在行进线上（横向偏差小于肩宽）时停步；机器人让到一边后继续走
            if n > 1e-9:
                along = float(rel @ heading) / n
                across = abs(float(rel[0] * heading[1] - rel[1] * heading[0])) / n
                blocked = 0.0 < along < self._stop_d and across < 0.45
        if not blocked:
            self._s += dt * self._speed
        s = self._s % total if self._loop else min(self._s, total)
        i = int(np.searchsorted(self._cum, s, side="right") - 1)
        i = min(i, len(self._route) - 2)
        u = (s - self._cum[i]) / max(self._cum[i + 1] - self._cum[i], 1e-9)
        xy = self._route[i] + u * (self._route[i + 1] - self._route[i])
        d.mocap_pos[self._mid] = [xy[0], xy[1], 0.0]

    def position(self) -> np.ndarray:
        return np.array(self._sim.data.mocap_pos[self._mid][:2])


class MujocoBatteryDevice:
    """把 `SimBattery` 包成可按配置组装的电池设备（`robot.battery`，实现 `emb_core.interfaces.Battery`）。

    配置：`battery: {type: mujoco, model_path: ..., capacity_wh: 100, dock_xy_m: [x, y], ...}`；
    底盘对象由 `RobotAssembly` 通过 `ctx.extras["_base_device"]` 传入（电池耗电取决于底盘速度）。
    首次访问时才创建（需要底盘已连接）。
    """

    def __init__(
        self, model_path: str, base: Any, cache: SimCache, clock: Clock, **params: Any
    ) -> None:
        self._path = Path(model_path)
        self._base = base
        self._cache = cache
        self._clock = clock
        self._params = dict(params)
        self._bat: SimBattery | None = None
        self._soc0 = float(self._params.pop("soc0", 1.0))

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> MujocoBatteryDevice:
        params = dict(cfg)
        path = str(ctx.resolve_path(params.pop("model_path")))
        base = ctx.extras.get("_base_device")
        if base is None:
            raise ConfigError("MuJoCo 电池需要底盘（robot.base）")
        return cls(path, base, cache_from(ctx), ctx.clock, **params)

    def _ensure(self) -> SimBattery:
        if self._bat is None:
            raw = getattr(self._base, "inner", self._base)
            if getattr(raw, "_sim", None) is None:
                raise DeviceNotConnectedError("电池依赖的底盘尚未连接")
            self._bat = SimBattery(
                _get_sim(self._path, self._clock, self._cache), raw, soc0=self._soc0, **self._params
            )
        return self._bat

    @property
    def sim_battery(self) -> SimBattery:
        return self._ensure()

    def voltage(self) -> float:
        try:
            return self._ensure().voltage()
        except DeviceNotConnectedError:
            return float(self._params.get("v_full", 25.2))

    def soc(self) -> float:
        return self._ensure().soc()

    @property
    def charging(self) -> bool:
        return self._ensure().charging

    @property
    def dock_xy(self) -> tuple[float, float] | None:
        return self._ensure().dock_xy

    @property
    def dock_radius(self) -> float:
        return self._ensure().dock_radius

    def set_soc(self, soc: float) -> None:
        self._ensure().set_soc(soc)


def _lidar_from_config(cfg: dict[str, Any], ctx: BuildContext) -> MujocoLidar:
    return MujocoLidar.from_config(cfg, ctx)
