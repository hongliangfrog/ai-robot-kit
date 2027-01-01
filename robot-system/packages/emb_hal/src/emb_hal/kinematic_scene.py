"""纯 Python 的运动学抓取场景（无物理引擎，ADR-0016）。

用途：抓取放置任务、脚本专家、数据生成流程的逻辑测试和 CI；不代表真实接触动力学。

模型：
- 机械臂是 `SimArm`（一阶跟踪），TCP 位置由运动学链算出；
- 物体是刚体点：夹爪**闭合**且 TCP 与物体距离 < `grasp_radius_m` 时"附着"在 TCP 上随动；
  夹爪张开时释放，物体落到桌面高度（`table_height_m + object_half_height_m`）；
- 域随机化：按种子扰动物体初始位置（`spawn_jitter_m`）。

配置::

    arms:
      main:
        type: kinematic_scene_arm
        scene: tabletop            # 同名场景在多个设备间共享
        chain: sim_so101           # configs/robot/chains/<名>.yaml
        num_joints: 6
        gripper: {joint: j6, open_rad: 1.0, closed_rad: 0.0}
        objects: {cube: [0.25, 0.0], bowl: [0.2, 0.15]}
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.geometry import Transform
from emb_core.gripper import GripperSpec
from emb_core.kinematics import KinematicChain
from emb_core.registry import BuildContext
from emb_core.types import FloatArray, JointCommand, JointState
from emb_hal.sim_arm import SimArm

# 同名场景在同一次组装（同一个 BuildContext）的多个设备间共享；缓存放在 ctx.extras 里，
# 会话结束即释放。不用模块级缓存：id(ctx) 可能被复用，导致新会话拿到旧场景和旧时钟。
_CACHE_KEY = "_kinematic_scenes"


class KinematicScene:
    """物体刚体点 + 夹爪附着规则。实现 `emb_core.interfaces.SimScene`。"""

    def __init__(
        self,
        chain: KinematicChain,
        gripper: GripperSpec,
        objects: Mapping[str, Sequence[float]],
        table_height_m: float = 0.0,
        object_half_height_m: float = 0.015,
        grasp_radius_m: float = 0.03,
        spawn_jitter_m: float = 0.0,
        stack_radius_m: float = 0.05,
        stack_height_m: float = 0.02,
        T_world_base: FloatArray | None = None,
    ) -> None:
        if not objects:
            raise ConfigError("场景至少需要一个物体")
        self.stack_radius_m = float(stack_radius_m)
        self.stack_height_m = float(stack_height_m)
        self.chain = chain
        self.gripper = gripper
        self.table_z_m = float(table_height_m) + float(object_half_height_m)
        self.grasp_radius_m = float(grasp_radius_m)
        self.spawn_jitter_m = float(spawn_jitter_m)
        self._T_world_base = (
            np.eye(4) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)
        )
        self._initial = {
            k: np.array([float(v[0]), float(v[1]), self.table_z_m if len(v) < 3 else float(v[2])])
            for k, v in objects.items()
        }
        self._pos: dict[str, FloatArray] = {k: v.copy() for k, v in self._initial.items()}
        self._attached: str | None = None
        self._grasp_offset = np.zeros(3)
        self.arm: SimArm | None = None

    # ---------------------------------------------------------------- SimScene

    @property
    def object_names(self) -> tuple[str, ...]:
        return tuple(self._pos)

    def object_pose(self, name: str) -> FloatArray:
        self.update()
        if name not in self._pos:
            raise ValidationError(f"场景中没有物体 {name!r}，现有 {list(self._pos)}")
        T = np.eye(4)
        T[:3, 3] = self._pos[name]
        return T

    def set_object_pose(self, name: str, T_world_obj: FloatArray) -> None:
        if name not in self._pos:
            raise ValidationError(f"场景中没有物体 {name!r}")
        self._pos[name] = np.asarray(T_world_obj, dtype=np.float64)[:3, 3].copy()
        if self._attached == name:
            self._attached = None

    def reset(self, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed) if seed is not None else None
        for k, p in self._initial.items():
            q = p.copy()
            if rng is not None and self.spawn_jitter_m > 0:
                q[:2] += rng.uniform(-self.spawn_jitter_m, self.spawn_jitter_m, size=2)
            self._pos[k] = q
        self._attached = None

    def T_world_base(self, arm: str) -> FloatArray:
        return self._T_world_base.copy()

    # ---------------------------------------------------------------- 物体更新

    @property
    def attached(self) -> str | None:
        return self._attached

    def _tcp_world(self, q: FloatArray) -> FloatArray:
        n = self.chain.num_joints
        p_base = self.chain.tcp_position_m(q[:n])
        return (self._T_world_base @ np.append(p_base, 1.0))[:3]

    def update(self) -> None:
        """按当前关节状态更新附着关系和物体位置（设备每次读写后调用）。"""
        if self.arm is None or not self.arm.is_connected:
            return
        q = np.asarray(self.arm.peek_position_rad())
        tcp = self._tcp_world(q)
        gi = self.gripper.index_in(self.arm.joint_names)
        closed = self.gripper.opening(float(q[gi])) < 0.2
        if self._attached is not None:
            if closed:
                self._pos[self._attached] = tcp + self._grasp_offset
                return
            released = self._attached
            self._attached = None
            self._pos[released][2] = self._support_height(released)
            return
        if closed:
            best, best_d = None, self.grasp_radius_m
            for k, p in self._pos.items():
                d = float(np.linalg.norm(p - tcp))
                if d <= best_d:
                    best, best_d = k, d
            if best is not None:
                self._attached = best
                self._grasp_offset = self._pos[best] - tcp

    def _support_height(self, name: str) -> float:
        """释放后落下的高度：落在其他物体（如碗）的水平范围内时放在其上方，否则落到桌面。"""
        p = self._pos[name]
        for k, other in self._pos.items():
            if k != name and float(np.linalg.norm(other[:2] - p[:2])) < self.stack_radius_m:
                return float(other[2]) + self.stack_height_m
        return self.table_z_m


class KinematicSceneArm(SimArm):
    """挂在 `KinematicScene` 上的仿真机械臂；每次读写后更新物体。"""

    def __init__(self, scene: KinematicScene, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.scene = scene
        scene.arm = self
        n = scene.chain.num_joints
        if n > len(self.joint_names):
            raise ConfigError(f"运动学链有 {n} 个关节，机械臂只有 {len(self.joint_names)} 个")
        scene.gripper.index_in(self.joint_names)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> KinematicSceneArm:
        params = dict(cfg)
        scene_name = str(params.pop("scene", "default"))
        chain_ref = params.pop("chain")
        gripper = GripperSpec.from_dict(params.pop("gripper"))
        objects = params.pop("objects")
        scene_kw = {
            k: params.pop(k)
            for k in (
                "table_height_m",
                "object_half_height_m",
                "grasp_radius_m",
                "spawn_jitter_m",
                "stack_radius_m",
                "stack_height_m",
            )
            if k in params
        }
        cache: dict[str, KinematicScene] = ctx.extras.setdefault(_CACHE_KEY, {})
        scene = cache.get(scene_name)
        if scene is None:
            if isinstance(chain_ref, Mapping):
                chain = KinematicChain.from_dict(chain_ref)
            else:
                root = ctx.config_root or Path("configs")
                chain = KinematicChain.from_yaml(
                    Path(root) / "robot" / "chains" / f"{chain_ref}.yaml"
                )
            scene = KinematicScene(chain, gripper, objects, **scene_kw)
            cache[scene_name] = scene
        return cls(scene=scene, clock=ctx.clock, **params)

    def peek_position_rad(self) -> FloatArray:
        """当前关节位置（不触发场景更新，避免递归）。"""
        self._integrate()
        return self._q.copy()

    def read_state(self) -> JointState:
        state = super().read_state()
        self.scene.update()
        return state

    def send_command(self, cmd: JointCommand) -> None:
        super().send_command(cmd)
        self.scene.update()

    def set_position(self, q_rad: Sequence[float]) -> None:
        super().set_position(q_rad)
        self.scene.update()


def base_transform(scene: KinematicScene) -> Transform:
    return Transform.from_matrix(scene.T_world_base("main"))
