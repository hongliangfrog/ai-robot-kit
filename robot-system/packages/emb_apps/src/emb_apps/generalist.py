"""通用能力层（ADR-0023）：开放词汇感知 + 场景图世界模型 + 自然语言理解 + 参数化技能 + 追问。

挂在现有 `HumanoidAgent` 之上，不替换它：
- 感知：`OpenVocabDetector`（类别无关分割 + 属性 + 原型库 / 可选视觉语言模型打标签）→ `SceneGraph`；
- 技能：`pick_object(object_id)`、`place_on(surface, near?)`、`look_at(surface)`、`handover()`、`put_back()`，
  复用 `HumanoidAgent` 的导航、停靠、安全链与 `ManipulationSkills` 的轨迹；
- 任务：`GeneralistAgent.handle(text)` → 意图解析 → 落地 → 编译 → 执行（执行中搜索后重新编译）；
  需要追问时返回 `Clarification`，用户回答后 `answer(...)` 继续。

旧接口（`agent.run("把红色方块放到碗里")`、`MissionAgent`）保持不变。
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.config import load_yaml
from emb_core.errors import ConfigError, PlanningError
from emb_core.interfaces import Plan, SkillResult, SkillStatus
from emb_core.log import get_logger
from emb_core.tracing import TRACER
from emb_core.types import Pose2D
from emb_mapping.open_vocab import OpenVocabDetection, OpenVocabDetector, make_labeler
from emb_mapping.projection import detection_to_map, mask_to_map
from emb_mapping.scene_graph import SceneGraph
from emb_task.generalist import Compiled, GeneralistCompiler, Vocabulary
from emb_task.intent import Clarification, Intent, LLMIntentParser, RuleIntentParser

_log = get_logger(__name__)

GENERALIST_SKILLS = (
    "navigate_to",
    "go_home",
    "pick_object",
    "place_on",
    "look_at",
    "handover",
    "put_back",
    "pick_bimanual",
    "open_part",
    "press_button",
)


@dataclass
class GeneralistResult:
    success: bool
    reason: str
    intent: dict[str, Any] | None = None
    plan: list[dict[str, Any]] = field(default_factory=list)
    clarification: Clarification | None = None
    notes: list[str] = field(default_factory=list)
    steps: list[tuple[str, str, str]] = field(default_factory=list)  # (技能, 参数, 结果)
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "reason": self.reason,
            "intent": self.intent,
            "plan": self.plan,
            "clarification": None
            if self.clarification is None
            else {
                "question": self.clarification.question,
                "options": self.clarification.options,
                "slot": self.clarification.slot,
            },
            "notes": self.notes,
            "steps": [list(s) for s in self.steps],
            "duration_s": round(self.duration_s, 2),
        }


class GeneralistAgent:
    """通用指令执行。`agent` 是 `HumanoidAgent`；`world` 是场景图；`compiler` 编译意图。"""

    def __init__(
        self,
        agent: Any,
        world: SceneGraph,
        detector: OpenVocabDetector,
        compiler: GeneralistCompiler,
        parser: Any,
        max_replans: int = 3,
    ) -> None:
        self.agent = agent
        self.world = world
        self.detector = detector
        self.compiler = compiler
        self.parser = parser
        self.max_replans = int(max_replans)
        self.origin: dict[str, np.ndarray] = {}  # 物体被拿起前的位置（put_back 用）
        self.holding_id: dict[str, str] = {}  # 手臂 → 实例 id
        self.pending: tuple[Intent, str] | None = None  # 等待用户回答的（意图，槽位）
        # 恢复时临时改抓取高度（实例 id → 相对中心的高度）
        self.grasp_override: dict[str, float] = {}
        # 抓取前近处重新落地：原实例 id → 新实例 id
        self.rebind: dict[str, str] = {}
        # 飞行记录器（flight_recorder.FlightRecorder）：失败时保存现场，可离线重放
        self.recorder: Any = None
        self.task_id = ""  # 当前任务 id（服务设置，写进飞行记录）
        # v7 主链路接入（docs/history/industry-gap-v7.md）
        from emb_core.cancel import NEVER
        from emb_task.monitor import ExecutionMonitor

        self.monitor = ExecutionMonitor(clock=lambda: float(agent.session.clock.now_s()))  # G3
        self.grasp_memory: Any = None  # G4：emb_skills.grasp_planner.GraspMemory
        self.grasp_memory_path: Path | None = None
        self.memory: Any = None  # G5：emb_mapping.memory.PlacementMemory
        self.memory_path: Path | None = None
        self.data_engine: Any = None  # G6：emb_data.data_engine.DataEngine
        self.cancel_token = NEVER  # G11：服务为每个任务设置新的取消令牌
        # 能力盘点 2026-09-29：材质评估（透明 / 反光）、交互（抽屉 / 门 / 按钮）、双臂搬运、学习型抓取
        self.material: dict[str, Any] = {}  # 实例 id → emb_mapping.material.MaterialAssessment
        self.check_material = True
        self.interaction: Any = None  # emb_skills.interaction.InteractionSkills
        self.bimanual: Any = None  # emb_skills.bimanual.BimanualSkills
        self.learned_pick: Any = None  # emb_skills.learned.LearnedSkill（可选）
        self.buttons: dict[
            str, dict[str, Any]
        ] = {}  # 按钮 id → {"point", "normal", "names", "place"}
        self.floor_nav: Any = None  # FloorNavigator（多楼层；None = 单层）
        compiler.parts = self.parts_view
        # 产品待办 P8 / P9：执行前确认与计划预告
        from emb_task.confirmation import ConfirmConfig

        self.confirm_config = ConfirmConfig.from_dict(getattr(compiler.vocab, "confirm", None))
        self._confirmed = False
        self.announce: Any = None  # 计划预告回调（语音播报），由服务设置
        self.privacy: Any = None  # emb_apps.privacy.PrivacyGuard：隐私模式 / 隐私区（不存图）
        # 产业级清单 1.4：3D 物体跟踪（可选，None = 只用场景图关联）、实例点云、已知物体模型点云（类别 → N×3）
        self.tracker: Any = None  # emb_mapping.object_tracker.ObjectTracker
        self._track_owner: dict[int, str] = {}
        self.clouds: dict[str, np.ndarray] = {}
        self.models: dict[str, np.ndarray] = {}
        # 产业级清单 1.7：多目标任务的符号规划兜底（编译器给不出计划时）
        self.symbolic: Any = None  # emb_task.symbolic.Domain
        # 落地剩余模块：抓取质量（对跖 / 摩擦锥，需要实例点云）参与候选排序；配置 perception.grasp_quality，默认关
        self.grasp_quality = False
        # 底盘选位（逆可达性）：抓取失败的"换站位"恢复先按可达性地图选最优站位导航过去，失败再用停靠微调
        self.base_placement = False
        self._reach_maps: dict[str, Any] = {}

    # ------------------------------------------------------------ 感知

    def perceive(self, frames: int = 2) -> list[OpenVocabDetection]:
        a = self.agent
        seen: list[OpenVocabDetection] = []
        frame_dets: list[tuple[str, Any]] = []  # (实例 id, Detection3D)：本帧给跟踪器的检测
        for _ in range(frames):
            obs = a.session.robot.read_observation()
            frame = obs.images["head"]
            T = a.T_world_cam()
            if self.recorder is not None:
                rx, ry, _ = self._robot()
                # 隐私模式 / 隐私区：感知照常在内存里用，但不进飞行记录（不落盘）
                if self.privacy is None or self.privacy.allow_image_storage((rx, ry)):
                    self.recorder.push(frame, T, obs.stamp_s)
            for det in self.detector.detect(frame):
                p = mask_to_map(det, frame, T)
                if p is None:
                    p = detection_to_map(det, frame, T)
                if p is None:
                    continue
                o = self.world.observe(
                    det.label, p, obs.stamp_s, det.score, getattr(det, "attributes", None)
                )
                if o is not None and isinstance(det, OpenVocabDetection):
                    seen.append(det)
                    if det.mask is not None and frame.depth_m is not None:
                        # 产业级清单 1.4：保存该实例的世界系点云（6D 位姿 / 双臂长轴 / OBB 用），只留最近一帧
                        cloud = self._mask_cloud(frame, det.mask, T)
                        if cloud is not None and len(cloud) >= 20:
                            self.clouds[o.id] = cloud
                    if self.tracker is not None:
                        from emb_mapping.object_tracker import Detection3D

                        frame_dets.append((o.id, Detection3D(np.asarray(p, float), str(det.label))))
                    if self.check_material and det.mask is not None:
                        from emb_mapping.material import assess

                        attrs = det.attributes
                        width = float(attrs.dims_m[1]) if attrs is not None else None
                        self.material.setdefault(o.id, []).append(
                            assess(frame.color, frame.depth_m, det.mask, width)
                        )
                        del self.material[o.id][:-5]  # 只保留最近 5 帧
            if self.tracker is not None and frame_dets:
                # 跟踪器平滑位置（多帧卡尔曼）；确认的轨迹回写到场景图实例（按关联的实例 id）
                confirmed = self.tracker.update([d for _, d in frame_dets], dt=0.1)
                by_pos = {tuple(np.round(d.position, 4)): oid for oid, d in frame_dets}
                for t in confirmed:
                    oid = self._track_owner.get(t.id)
                    if oid is None:
                        near = min(
                            by_pos,
                            key=lambda k: float(np.linalg.norm(np.asarray(k) - t.x[:3])),
                            default=None,
                        )
                        if (
                            near is not None
                            and float(np.linalg.norm(np.asarray(near) - t.x[:3])) < 0.05
                        ):
                            oid = self._track_owner[t.id] = by_pos[near]
                    inst = self.world.objects.get(oid or "")
                    if inst is not None and not inst.held_by:
                        inst.position_m = np.asarray(t.x[:3], float).copy()
            frame_dets = []
            a.session.clock.sleep_until_s(a.session.clock.now_s() + 0.1)
        return seen

    def _mask_cloud(self, frame: Any, mask: np.ndarray, T: Any) -> np.ndarray | None:
        k = frame.intrinsics
        if k is None:
            return None
        d = np.asarray(frame.depth_m, float)
        m = np.asarray(mask, bool) & (d > 0.05) & np.isfinite(d)
        if not m.any():
            return None
        vs, us = np.nonzero(m)
        z = d[vs, us]
        pc = np.stack([(us - k.cx) / k.fx * z, (vs - k.cy) / k.fy * z, z], axis=1)
        if len(pc) > 2000:
            pc = pc[np.linspace(0, len(pc) - 1, 2000).astype(int)]
        return np.asarray(T.apply(pc))

    def object_frame(self, oid: str) -> dict[str, Any] | None:
        """实例的几何：OBB（中心、主轴、半长）与可选 6D 位姿（有模型点云时，`emb_mapping.pose_estimation`）。"""
        P = self.clouds.get(oid)
        if P is None:
            return None
        from emb_mapping.geometry3d import obb

        b = obb(P)
        out: dict[str, Any] = {
            "center": b.center,
            "axes": b.axes,
            "half": b.half,
            "long_axis_xy": (float(b.axes[0, 0]), float(b.axes[1, 0])),
        }
        o = self.world.objects.get(oid)
        model = self.models.get(o.category) if o is not None else None
        if model is not None:
            from emb_mapping.pose_estimation import estimate

            est = estimate(model, P)
            if est.confidence > 0.3:
                out["pose"] = est.T
                out["pose_confidence"] = est.confidence
        return out

    def snapshot(self) -> list[dict[str, Any]]:
        now = self.agent.session.clock.now_s()
        zh = self.compiler.vocab.category_zh
        out = []
        for o in self.world.objects.values():
            a = o.attributes
            out.append(
                {
                    "id": o.id,
                    "category": o.category,
                    "color": a.color if a else None,
                    "size": a.size if a else None,
                    "surface": o.surface,
                    "held_by": o.held_by,
                    "position": [float(v) for v in o.position_m],
                    "dims_m": [float(v) for v in a.dims_m] if a else None,
                    "material": self._material_kind(o.id),
                    "confidence": self.world.confidence(o, now) or 0.01,
                    "description": o.describe_zh(zh) + (f"（{o.surface}上）" if o.surface else ""),
                }
            )
        return out

    def _robot(self) -> tuple[float, float, float]:
        p = self.agent.navigator.pose()
        return (p.x_m, p.y_m, p.yaw_rad)

    def _material(self, oid: str) -> Any:
        from emb_mapping.material import fuse

        return fuse(self.material.get(oid, []))

    def _material_kind(self, oid: str) -> str | None:
        m = self._material(oid)
        return None if m is None else str(m.kind)

    def parts_view(self) -> dict[str, dict[str, Any]]:
        """可交互部件（给编译器）：场景图里的抽屉 / 门 + 配置的按钮。"""
        out: dict[str, dict[str, Any]] = {}
        for pid, p in self.world.articulated.items():
            out[pid] = {
                "kind": p.kind,
                "names": list(p.names),
                "place": p.place
                or (
                    self.world.surfaces[p.surface].place if p.surface in self.world.surfaces else ""
                ),
                "opening": float(p.opening),
                "max_open": float(p.max_open),
            }
        for bid, b in self.buttons.items():
            out[bid] = {
                "kind": "button",
                "names": list(b.get("names", ())),
                "place": str(b.get("place", "")),
            }
        return out

    # ------------------------------------------------------------ 技能

    def _holding_arm(self) -> str | None:
        return next((k for k, h in self.agent.manip.holding.items() if h), None)

    def look_at(self, surface: str) -> SkillResult:
        s = self.world.surfaces.get(surface)
        if s is None:
            return SkillResult(SkillStatus.FAILED, f"unknown_surface: {surface}")
        r: SkillResult = (
            self.agent.navigate(s.place) if s.place else SkillResult(SkillStatus.SUCCEEDED, "here")
        )
        if not r.ok:
            return r
        # 实例 id 保持稳定（追问里给用户的选项、正在进行的计划都引用 id）：
        # 新观测与已有实例关联；这次站在台面前却没再看到的旧实例才删掉（被人拿走了）
        t0 = self.agent.session.clock.now_s()
        before = {o.id for o in self.world.on_surface(surface)}
        self.perceive(3)
        seen = {o.id for o in self.world.on_surface(surface) if o.last_seen_s >= t0}
        for oid in before - seen - set(self.holding_id.values()):
            self.world.forget(oid)
        n = len(self.world.on_surface(surface))
        self.agent.say(f"  看了{s.names[0] if s.names else surface}：{n} 个东西")
        return SkillResult(SkillStatus.SUCCEEDED, "looked", info={"objects": n})

    def pick_object(self, object_id: str) -> SkillResult:
        o = self.world.objects.get(object_id)
        if o is None:
            return SkillResult(SkillStatus.FAILED, f"not_found: {object_id}")
        # 最后一米：只用当前站位的新观测定位物体（到位后更准；也可能已被人拿走）
        self.world.refresh(object_id)
        self.perceive(3)
        o = self.world.objects.get(object_id)
        if o is None:
            return SkillResult(SkillStatus.FAILED, f"not_found: {object_id}")
        # 材质 / 尺寸不适合抓 → 直接说明原因，不去空抓三次
        mat = self._material(object_id)
        if mat is not None and not mat.graspable:
            return SkillResult(
                SkillStatus.FAILED, f"ungraspable: {mat.reason}", info={"material": mat.to_dict()}
            )
        self.origin[object_id] = o.position_m.copy()
        r: SkillResult
        if self.learned_pick is not None:
            # 学习型抓取（灰度 / 回滚 / 解析兜底都在 LearnedSkill 内部）。策略只控制 learned_arm 这条臂；
            # 解析兜底（agent.pick）自己登记 holding，策略成功时由这里登记
            r = self.learned_pick.execute({"object": object_id})
            arm_l = str(getattr(self.learned_pick, "arm", "") or next(iter(self.agent.manip.arms)))
            if r.ok and "fallback" not in r.info and self.agent.manip.holding.get(arm_l) is None:
                self.agent.manip.holding[arm_l] = object_id
        else:
            r = self.agent.pick(object_id)
        if r.ok:
            arm = self._holding_arm()
            if arm is not None:
                self.holding_id[arm] = object_id
                self.world.mark_held(object_id, arm)
        return r

    def _place_at(
        self, key: str, p: np.ndarray, release_above_m: float | None = None
    ) -> SkillResult:
        arm = self._holding_arm()
        oid = self.holding_id.get(arm or "", "")
        manip = self.agent.manip
        if self.bimanual is not None and self.bimanual.holding is not None:
            # 双臂夹抱的大件：两手同步放下
            rb: SkillResult = self.bimanual.place(p + np.array([0.0, 0.0, self._half_height(oid)]))
            if rb.ok and oid:
                self.world.mark_placed(
                    oid,
                    p + np.array([0.0, 0.0, self._half_height(oid)]),
                    self.agent.session.clock.now_s(),
                )
                for a in list(self.holding_id):
                    if self.holding_id[a] == oid:
                        self.holding_id.pop(a)
            return rb
        manip.place_targets[key] = lambda p=p: p.copy()
        manip.release_height_m = release_above_m
        try:
            r: SkillResult = self.agent.place(key)
        finally:
            manip.place_targets.pop(key, None)
            manip.release_height_m = None
        if r.ok and oid:
            self.world.mark_placed(
                oid,
                p + np.array([0.0, 0.0, self._half_height(oid)]),
                self.agent.session.clock.now_s(),
            )
            self.holding_id.pop(arm or "", None)
        return r

    def _half_height(self, oid: str) -> float:
        o = self.world.objects.get(oid)
        return float(o.attributes.dims_m[2]) / 2 if o is not None and o.attributes else 0.015

    def place_on(self, surface: str, near: str = "") -> SkillResult:
        arm = self._holding_arm()
        if arm is None:
            return SkillResult(SkillStatus.FAILED, "not_holding")
        before = None
        if near:
            c0 = self.world.objects.get(near)
            before = None if c0 is None else c0.position_m.copy()
            self.world.refresh(near)
        self.perceive(3)
        if near:
            c = self.world.objects.get(near)
            if c is None:
                return SkillResult(SkillStatus.FAILED, f"location_not_found: {near}")
            if before is not None and float(np.linalg.norm(c.position_m[:2] - before[:2])) > 0.04:
                # 新旧估计差得多：再看一次确认（容器可能刚被挪过，或一帧深度有噪声）
                self.world.refresh(near)
                self.perceive(3)
                c = self.world.objects.get(near) or c
            # 放进容器：落点 = 容器中心、容器底部上方（容器位置是可见表面的中心）
            p = c.position_m.copy()
            if c.attributes is not None:
                p[2] = p[2] - c.attributes.dims_m[2] / 2 + 0.005
            # 放进容器：在容器口上方 2 cm 松手（默认的 5 cm 下落高度会让小物体在碗沿上弹出去）
            rim = float(c.attributes.dims_m[2]) if c.attributes is not None else 0.03
            return self._place_at(f"near:{near}", p, release_above_m=max(0.0, rim + 0.02 - 0.005))
        base = self.agent.navigator.pose()
        spot = self.world.free_spot(surface, prefer_xy=(base.x_m, base.y_m))
        if spot is None:
            return SkillResult(SkillStatus.FAILED, f"location_not_found: {surface}")
        return self._place_at(f"surface:{surface}", spot)

    def put_back(self, object_id: str) -> SkillResult:
        p = self.origin.get(object_id)
        if p is None:
            return SkillResult(SkillStatus.FAILED, f"location_not_found: origin of {object_id}")
        sid = self.world.surface_of(p)
        s = self.world.surfaces.get(sid or "")
        if s is not None and s.place:
            r: SkillResult = self.agent.navigate(s.place)
            if not r.ok:
                return r
        q = p.copy()
        q[2] = s.z_m if s is not None else p[2] - self._half_height(object_id)
        return self._place_at(f"origin:{object_id}", q)

    def handover(self) -> SkillResult:
        """把手里的东西交给人：到达地点后手臂前伸、张开夹爪（真机上应先等人手接近；这里在前方 25 cm 松手）。"""
        arm = self._holding_arm()
        if arm is None:
            return SkillResult(SkillStatus.FAILED, "not_holding")
        a = self.agent
        T = np.asarray(a.frames.T_map(arm))
        p = (T @ np.array([0.22, 0.0, 0.05, 1.0]))[:3]
        a.say("  请接住")
        oid = self.holding_id.get(arm, "")
        r = self._place_at("handover", p)
        if oid:
            self.world.forget(oid)
        return r

    def _execute_step(self, skill: str, args: Mapping[str, Any]) -> SkillResult:
        if skill == "navigate_to":
            target = str(args["target"])
            fn = self.floor_nav
            if fn is not None and target not in self.agent.places:
                nav = fn.go(target)  # 目标在别的楼层：换层导航
            else:
                nav = self.agent.navigate(target)
            if nav.ok:
                # 到了一个地点就顺便看一眼（新观测与已有实例关联，id 不变；新东西加进来）
                self.perceive(2)
            return nav
        if skill == "go_home":
            home: SkillResult = self.agent.navigate("home")
            return home
        if skill == "pick_object":
            return self.pick_object(str(args["object_id"]))
        if skill == "place_on":
            return self.place_on(str(args["surface"]), str(args.get("near", "")))
        if skill == "look_at":
            return self.look_at(str(args["surface"]))
        if skill == "handover":
            return self.handover()
        if skill == "put_back":
            return self.put_back(str(args["object_id"]))
        if skill == "pick_bimanual":
            return self.pick_bimanual(str(args["object_id"]))
        if skill == "open_part":
            return self.open_part(str(args["part_id"]), float(args.get("target", 1.0)))
        if skill == "press_button":
            return self.press_button(str(args["part_id"]))
        return SkillResult(SkillStatus.FAILED, f"skill_not_implemented: {skill}")

    # ------------------------------------------------------------ 交互 / 双臂

    def pick_bimanual(self, object_id: str) -> SkillResult:
        if self.bimanual is None:
            return SkillResult(SkillStatus.FAILED, "skill_not_implemented: pick_bimanual")
        self.world.refresh(object_id)
        self.perceive(3)
        o = self.world.objects.get(object_id)
        if o is None or o.attributes is None:
            return SkillResult(SkillStatus.FAILED, f"not_found: {object_id}")
        # 长边方向：点云 OBB 主轴（产业级清单 1.4），没有点云时退回属性 / x 轴
        geo = self.object_frame(object_id)
        axis = (
            (geo["long_axis_xy"] if geo is not None else None)
            or getattr(o.attributes, "long_axis_xy", None)
            or (1.0, 0.0)
        )
        self.origin[object_id] = o.position_m.copy()
        r: SkillResult = self.bimanual.pick(object_id, o.position_m, axis, o.attributes.dims_m)
        if r.ok:
            for arm in r.info.get("arms", []):
                self.holding_id[arm] = object_id
            self.world.mark_held(object_id, "both")
        return r

    def open_part(self, part_id: str, target: float) -> SkillResult:
        part = self.world.articulated.get(part_id)
        if part is None:
            return SkillResult(SkillStatus.FAILED, f"not_found: {part_id}")
        if self.interaction is None:
            return SkillResult(SkillStatus.FAILED, "skill_not_implemented: open_part")
        r: SkillResult = self.interaction.open_part(part, target)
        return r

    def press_button(self, part_id: str) -> SkillResult:
        b = self.buttons.get(part_id)
        if b is None:
            return SkillResult(SkillStatus.FAILED, f"not_found: {part_id}")
        if self.interaction is None:
            return SkillResult(SkillStatus.FAILED, "skill_not_implemented: press_button")
        r: SkillResult = self.interaction.press(b["point"], b.get("normal", (0.0, 0.0, 1.0)))
        return r

    # ------------------------------------------------------------ 任务

    def parse(self, text: str) -> Intent:
        if isinstance(self.parser, LLMIntentParser):
            return self.parser.parse(
                text, {"surfaces": list(self.world.surfaces), "objects": self.snapshot()}
            )
        it: Intent = self.parser.parse(text)
        return it

    def compile(self, intent: Intent, searched: bool = False) -> Compiled:
        holding = next(iter(self.holding_id.values()), None)
        return self.compiler.compile(intent, self.snapshot(), self._robot(), holding, searched)

    _CLAUSE_SPLIT = ("然后", "再把", "接着", "之后", "，再", "，并且", "；")

    def split_clauses(self, text: str) -> list[str]:
        t = text
        for s in self._CLAUSE_SPLIT:
            keep = "把" if s == "再把" else ""
            t = t.replace(s, "\n" + keep)
        parts = [p.strip("，。, ") for p in t.split("\n")]
        return [p for p in parts if p]

    def order_clauses(self, intents: list[Intent]) -> list[int]:
        """产业级清单 1.7：多个"搬"子句的执行顺序由符号规划决定（例如"把碗放到柜台，把杯子放进碗里"
        ——两种顺序都能执行时保持原顺序；只有一种合法时按规划器的顺序）。规划失败 → 原顺序。"""
        if self.symbolic is None or len(intents) < 2 or any(i.verb != "move" for i in intents):
            return list(range(len(intents)))
        snap = self.snapshot()
        cat_of = {str(o["id"]): str(o.get("category") or o["id"]) for o in snap}
        objs = sorted({str(o.get("category") or o["id"]) for o in snap})
        places = sorted(set(self.world.surfaces) | {"home"})
        init = {"robot_at home", "handempty"}
        for o in snap:
            c = cat_of[str(o["id"])]
            if o.get("surface"):
                init |= {f"on {c} {o['surface']}", f"clear {c}"}
            if c in self.compiler.vocab.containers:
                init.add(f"container {c}")
        goals, owner = [], []
        for k, it in enumerate(intents):
            obj = self.compiler.reference(it.object).category or it.object
            tgt = self.compiler.reference(it.target)
            if tgt.category and tgt.category in self.compiler.vocab.containers:
                goals.append(f"in {obj} {tgt.category}")
            elif tgt.surface:
                goals.append(f"on {obj} {tgt.surface}")
            else:
                return list(range(len(intents)))
            owner.append(k)
        plan = self.symbolic.plan(
            init, set(goals), {"place": places, "obj": objs}, max_expansions=5000
        )
        if not plan:
            return list(range(len(intents)))
        order: list[int] = []
        for name, args in plan:
            if name in ("place", "put_in"):
                g = f"on {args[0]} {args[1]}" if name == "place" else f"in {args[0]} {args[1]}"
                if g in goals and owner[goals.index(g)] not in order:
                    order.append(owner[goals.index(g)])
        order += [k for k in range(len(intents)) if k not in order]
        return order

    def handle(self, text: str) -> GeneralistResult:
        """一条自然语言指令（可含多个子句："把杯子放进碗里，再把碗放到柜台上"）：逐句理解 → 排序 → 执行。"""
        clauses = self.split_clauses(text)
        if len(clauses) <= 1:
            return self._handle_one(text)
        t0 = time.perf_counter()
        try:
            intents = [self.parse(c) for c in clauses]
        except PlanningError:
            return self._handle_one(text)  # 拆开后听不懂：按整句处理（可能本来就是一句）
        order = self.order_clauses(intents)
        total = GeneralistResult(True, "completed", {"clauses": clauses, "order": order})
        for k in order:
            self.agent.say(f"  子任务 {order.index(k) + 1}/{len(order)}：{clauses[k]}")
            r = self._run(intents[k], time.perf_counter())
            total.plan += r.plan
            total.steps += r.steps
            total.notes += r.notes
            if not r.success:
                total.success, total.reason, total.clarification = False, r.reason, r.clarification
                break
        total.duration_s = time.perf_counter() - t0
        return total

    def _handle_one(self, text: str) -> GeneralistResult:
        """一条自然语言指令：理解 → 落地 → 执行（或追问）。"""
        t0 = time.perf_counter()
        a = self.agent
        a.say(f"指令：{text}")
        try:
            intent = self.parse(text)
        except PlanningError as exc:
            return GeneralistResult(
                False, f"planning_failed: {exc}", duration_s=time.perf_counter() - t0
            )
        return self._run(intent, t0)

    def answer(self, value: str) -> GeneralistResult:
        """回答追问（控制台按钮的 value：实例 id 或台面名）。"""
        if self.pending is None:
            return GeneralistResult(False, "planning_failed: 没有待回答的问题")
        intent, slot = self.pending
        self.pending = None
        if slot == "confirm":
            if str(value).strip().lower() not in ("yes", "y", "确定", "是", "好", "好的", "对"):
                return GeneralistResult(False, "cancelled: user_declined", intent.to_dict())
            self._confirmed = True
            try:
                return self._run(intent, time.perf_counter())
            finally:
                self._confirmed = False
        new = Intent(
            intent.verb,
            value if slot == "object" else intent.object,
            value if slot == "target" else intent.target,
            intent.count,
            intent.raw,
            intent.source,
        )
        return self._run(new, time.perf_counter())

    def _run(self, intent: Intent, t0: float) -> GeneralistResult:
        a = self.agent
        res = GeneralistResult(False, "", intent.to_dict())
        searched = False
        for _ in range(self.max_replans + 1):
            try:
                comp = self.compile(intent, searched)
            except PlanningError as exc:
                res.reason = f"planning_failed: {exc}"
                break
            res.notes += comp.notes
            if comp.clarification is not None:
                self.pending = (intent, comp.clarification.slot)
                res.clarification = comp.clarification
                res.reason = "needs_clarification"
                a.say(f"  追问：{comp.clarification.question}")
                break
            assert comp.plan is not None
            res.plan = [{"skill": s.skill, "args": dict(s.args)} for s in comp.plan.steps]
            # 产品待办 P8 / P9：危险物品、放进垃圾桶、一次搬很多 → 执行前确认；其余给一句计划预告
            if not comp.bindings.get("__replan__"):
                from emb_task.confirmation import decide

                names = {
                    str(o["id"]): str(o.get("description") or o["id"]) for o in self.snapshot()
                }
                dec = decide(
                    intent,
                    comp.plan,
                    self.snapshot(),
                    self.confirm_config,
                    names,
                    confirmed=self._confirmed,
                    category_zh=self.compiler.vocab.category_zh,
                )
                if dec.need_confirm:
                    self.pending = (intent, "confirm")
                    res.clarification = Clarification(
                        dec.question,
                        [{"label": "确定", "value": "yes"}, {"label": "算了", "value": "no"}],
                        "confirm",
                    )
                    res.reason = "needs_clarification"
                    a.say(f"  确认：{dec.question}")
                    break
                if dec.announcement:
                    res.notes.append(dec.announcement)
                    if self.announce is not None:
                        self.announce(dec.announcement)
            a.say(
                "  计划："
                + " → ".join(
                    f"{s.skill}({', '.join(map(str, s.args.values()))})" for s in comp.plan.steps
                )
            )
            ok, why = self._execute(comp.plan, res, intent)
            if not ok and why == "replan":
                # 执行监控发现世界变了（物体被拿走 / 容器不见了）：按最新世界模型重新编译
                self.agent.say("  世界变了，重新安排")
                continue
            if not ok:
                res.reason = why  # needs_clarification（执行中追问）或失败原因
                break
            if comp.bindings.get("__replan__"):
                searched = True  # 搜索完成，世界模型已更新 → 重新编译真正的任务
                continue
            res.success, res.reason = True, "completed"
            break
        res.duration_s = time.perf_counter() - t0
        a.say(f"  结果：{'完成' if res.success else res.reason}")
        if not res.success and res.clarification is None and self.recorder is not None:
            self._record_failure(intent, res)
        return res

    def _record_failure(self, intent: Intent, res: GeneralistResult) -> None:
        """失败现场落盘（飞行记录器）：指令、意图、计划、步骤、世界模型、位姿、日志尾部 + 最近几帧。"""
        from emb_apps.explain import explain

        try:
            pose = self._robot()
        except Exception:
            pose = None
        path = self.recorder.record(
            res.reason,
            {
                "task_id": self.task_id,
                "instruction": intent.raw,
                "intent": intent.to_dict(),
                "plan": res.plan,
                "steps": [list(s) for s in res.steps],
                "explanation": explain(res.reason).to_dict(),
                "robot_pose": pose,
                "holding": dict(self.holding_id),
                "world": self.snapshot(),
                "surfaces": {
                    k: {
                        "bounds_xy_m": list(s.bounds_xy_m),
                        "z_m": s.z_m,
                        "names": list(s.names),
                        "place": s.place,
                    }
                    for k, s in self.world.surfaces.items()
                },
                "log": list(self.agent.log[-30:]),
                "sim_time_s": self.agent.session.clock.now_s(),
            },
        )
        if path is not None:
            res.notes.append(f"失败现场已保存：{path}")
            # G6：失败自动进数据引擎（样本库只存索引，数据留在飞行记录目录）
            if self.data_engine is not None:
                from emb_apps.flight_recorder import load

                try:
                    self.data_engine.ingest_flight_records([load(path)])
                except Exception:
                    pass

    # ------------------------------------------------------------ G4：抓取候选序列 + 学习

    def grasp_candidates(self, oid: str) -> list[Any]:
        """该实例的抓取候选（按评分排序）。只保留当前执行器支持的顶抓（侧抓需要手腕姿态控制，候选保留在记录里）。"""
        from emb_skills.grasp_planner import generate, score

        o = self.world.objects.get(oid)
        if o is None or o.attributes is None:
            return []
        s = self.world.surfaces.get(o.surface or "")
        support = s.z_m if s is not None else float(o.position_m[2]) - o.attributes.dims_m[2] / 2
        p = self.agent.navigator.pose()
        cands = generate(o.position_m, o.attributes.dims_m, support, (p.x_m, p.y_m))
        ranked = score(cands, o.category, memory=self.grasp_memory)
        if self.grasp_quality and oid in self.clouds:
            try:
                ranked = self._rescore_antipodal(ranked, self.clouds[oid])
            except Exception:  # 点云质量差 / 法向估计失败：保持原排序
                pass
        return ranked

    def _rescore_antipodal(self, ranked: list[Any], cloud: np.ndarray) -> list[Any]:
        """抓取质量（`emb_skills.grasp_quality`）：在实例点云上找每个顶抓闭合方向两侧的接触点，
        按摩擦锥余量加分；没有力闭合的候选排到后面（不删除：点云可能不完整）。"""
        from dataclasses import replace

        from emb_mapping.geometry3d import estimate_normals
        from emb_skills.grasp_quality import GripperSpec2F, score_pair

        P = np.asarray(cloud, float)
        N = estimate_normals(P, radius=0.02)
        ctr = P.mean(0)
        flip = np.sum((P - ctr) * N, axis=1) < 0
        N[flip] *= -1  # 外法向（相对质心朝外）
        spec = GripperSpec2F(max_width_m=0.06)
        out = []
        for g in ranked:
            if g.kind != "top":
                out.append(g)
                continue
            d = np.array([np.cos(g.yaw_rad), np.sin(g.yaw_rad), 0.0])
            slab = np.abs(P[:, 2] - g.position[2]) < 0.015  # 指尖高度附近的一层点
            rel = P - g.position
            near = slab & (np.linalg.norm(rel - np.outer(rel @ d, d), axis=1) < 0.01)
            if int(near.sum()) < 4:
                out.append(g)
                continue
            idx = np.nonzero(near)[0]
            t = rel[idx] @ d
            i1, i2 = idx[int(np.argmin(t))], idx[int(np.argmax(t))]
            pr = score_pair(P[i1], -N[i1], P[i2], -N[i2], ctr, spec)
            bonus = 1.0 * pr.cone_margin_rad / np.arctan(spec.mu) if pr is not None else -1.0
            out.append(
                replace(
                    g,
                    score=float(g.score + bonus),
                    reasons=(
                        *g.reasons,
                        f"antipodal={'none' if pr is None else round(pr.cone_margin_rad, 3)}",
                    ),
                )
            )
        return sorted(out, key=lambda g: -g.score)

    def _grasp_levels(self, oid: str) -> list[tuple[str, float | None, str]]:
        """恢复序列：[(名称, 抓取高度覆盖 None = 不改, 历史 key)]。候选里的顶抓按分数给出不同抓取高度。"""
        o = self.world.objects.get(oid)
        levels: list[tuple[str, float | None, str]] = [("redock", None, "")]
        seen: set[float] = set()
        for g in self.grasp_candidates(oid):
            if g.kind != "top" or o is None:
                continue
            dz = round(float(g.position[2] - o.position_m[2]), 3)
            if dz in seen:
                continue
            seen.add(dz)
            levels.append((f"top@{dz:+.3f}", dz, g.key))
        if len(levels) == 1:
            levels.append(("center", 0.0, "top:0"))
        return levels[:4]

    def _replace_base(self, arm: str, target: np.ndarray, res: GeneralistResult) -> bool:
        """底盘选位（`emb_skills.base_placement`）：可达性地图（每臂首次使用时离线采样一次）× 代价地图可停性，
        依次尝试最优的 3 个站位；导航成功即返回 True。"""
        from emb_skills.base_placement import ReachabilityMap, candidates

        a = self.agent
        m = a.manip.arms[arm]
        n = m.n_chain
        rmap = self._reach_maps.get(arm)
        if rmap is None:
            rmap = ReachabilityMap.build(m.chain, m.lower_rad[:n], m.upper_rad[:n], samples=6000)
            self._reach_maps[arm] = rmap
        assert a.frames is not None
        T_base_arm = np.asarray(a.frames.extrinsics[arm], float)
        planner = a.navigator.planner
        cands = candidates(np.asarray(target, float), rmap, T_base_arm, planner.is_free, top_k=3)
        for c in cands:
            r = a.navigator.go_to(Pose2D(c.x, c.y, c.yaw))
            res.steps.append(("base_placement", f"{c.x:.2f},{c.y:.2f}", r.reason))
            if r.status is SkillStatus.SUCCEEDED:
                a.say(f"  换站位（可达性 {c.reach:.2f}）")
                return True
        return False

    def _report_grasp(self, oid: str, key: str, ok: bool) -> None:
        o = self.world.objects.get(oid)
        if self.grasp_memory is None or o is None or not key:
            return
        self.grasp_memory.report(o.category, key, ok)
        if self.grasp_memory_path is not None:
            try:
                self.grasp_memory.save(self.grasp_memory_path)
            except OSError:
                pass

    def _recover_pick(self, oid: str, first: SkillResult, res: GeneralistResult) -> SkillResult:
        """抓取失败后的分级恢复：换站位 → 按候选评分依次换抓法；每次结果写回抓法历史。"""
        from emb_core.metrics import REGISTRY

        m = REGISTRY.counter("grasp_attempts_total", "抓取尝试", ["rank", "result"])
        m.inc(rank="0", result="fail")
        r = first
        for rank, (name, dz, key) in enumerate(self._grasp_levels(oid), start=1):
            o = self.world.objects.get(oid)
            if o is None:
                break
            self.agent.say(f"  恢复（{name}）：重新感知后再抓")
            if name == "redock":
                arm = self.agent.manip.choose_arm(o.position_m)
                if not (self.base_placement and self._replace_base(arm, o.position_m, res)):
                    self.agent.dock(arm, o.position_m)
            elif dz is not None:
                self.grasp_override[oid] = dz
            r = self.pick_object(oid)
            res.steps.append(("pick_object", f"{oid}@{name}", r.reason))
            m.inc(rank=str(rank), result="ok" if r.ok else "fail")
            self._report_grasp(oid, key, r.ok)
            if r.ok or r.status is SkillStatus.ABORTED:
                break
        self.grasp_override.pop(oid, None)
        return r

    # ------------------------------------------------------------ G11：取消后的善后

    def _safe_abort(self) -> None:
        """取消 / 中止：停底盘；手里有东西 → 放回拿起的地方（失败则原地松手前停在安全姿态）。"""
        base = getattr(self.agent.session.robot, "base", None)
        try:
            if base is not None:
                base.stop()
        except Exception:
            pass
        for _arm, oid in list(self.holding_id.items()):
            self.agent.say(f"  取消：把 {oid} 放回原处")
            try:
                r = self.put_back(oid)
                if not r.ok:
                    self.agent.manip.stow()
            except Exception:
                pass

    def _recheck(self, oid: str, phrase: str) -> Clarification | None:
        """抓取前在近处重新落地原来的指代：近处看得更清楚，远处以为只有一个的，可能其实有两个。

        仍唯一且是同一个 → 继续；变成歧义 → 追问（不猜）；变成另一个唯一实例 → 改抓那一个。
        用户已经通过回答指定过实例（phrase 就是 id）时不再检查。
        """
        if not phrase or phrase == oid or phrase.startswith("obj_"):
            return None
        self.perceive(2)
        _, g = self.compiler._ground_object(phrase, self.snapshot(), self._robot(), set())
        if g.status == "ambiguous":
            from emb_task.intent import options_from_candidates

            return Clarification(g.question, options_from_candidates(g.candidates), "object")
        if g.status == "ok" and g.object_id and g.object_id != oid:
            self.rebind[oid] = str(g.object_id)
        return None

    def _execute(
        self, plan: Plan, res: GeneralistResult, intent: Intent | None = None
    ) -> tuple[bool, str]:
        from emb_core.cancel import Cancelled
        from emb_core.metrics import REGISTRY

        searching = all(s.skill == "look_at" for s in plan.steps)
        self.rebind = {}
        m_skill = REGISTRY.histogram(
            "skill_duration_seconds", "技能耗时（仿真 / 真实时间）", ["skill", "status"]
        )
        for i, step in enumerate(plan.steps):
            # G11：技能边界检查取消（协作式）；手里有东西时放回原处再结束
            try:
                self.cancel_token.check()
            except Cancelled as exc:
                self._safe_abort()
                return False, f"cancelled: {exc}"
            # G3：前置条件（世界是否仍与计划假设一致）
            holding = next(iter(self.holding_id.values()), None)
            v = self.monitor.check_step(
                i, step, self.snapshot(), holding, list(self.world.surfaces)
            )
            if v is not None:
                self.agent.say(f"  执行监控：{v.detail}")
                res.steps.append(
                    (
                        step.skill,
                        ",".join(map(str, step.args.values())),
                        f"precondition: {v.detail}",
                    )
                )
                if v.action == "replan":
                    return False, "replan"
                return False, f"{step.skill}: precondition_failed: {v.detail}"
            if step.skill == "pick_object" and intent is not None and intent.count == 1:
                oid0 = str(step.args["object_id"])
                clar = self._recheck(oid0, intent.object)
                if clar is not None:
                    self.pending = (intent, clar.slot)
                    res.clarification = clar
                    self.agent.say(f"  走近看清楚了，追问：{clar.question}")
                    return False, "needs_clarification"
                if oid0 in self.rebind:
                    self.agent.say(f"  走近看清楚了：改为 {self.rebind[oid0]}")
                    step = type(step)(step.skill, {"object_id": self.rebind[oid0]})
            t_step = self.agent.session.clock.now_s()
            with TRACER.span(step.skill, **{k: str(v) for k, v in step.args.items()}) as sp:
                r = self._execute_step(step.skill, step.args)
                sp.set(reason=r.reason)
                if not r.ok:
                    sp.fail(r.reason)
            m_skill.observe(
                self.agent.session.clock.now_s() - t_step,
                skill=step.skill,
                status="ok" if r.ok else "fail",
            )
            res.steps.append((step.skill, ",".join(map(str, step.args.values())), r.reason))
            if searching and not r.ok and r.status is not SkillStatus.ABORTED:
                # 搜索时某张台面去不了：跳过，继续看下一张（最后没找到会追问）
                self.agent.say(f"  {step.args.get('surface')} 去不了（{r.reason}），跳过")
                continue
            if not r.ok and step.skill == "pick_object" and r.status is not SkillStatus.ABORTED:
                r = self._recover_pick(str(step.args["object_id"]), r, res)
            if not r.ok:
                return False, f"{step.skill}: {r.reason}"
        return True, ""


# ---------------------------------------------------------------- 组装


def build_generalist(
    agent: Any, nav_cfg: Mapping[str, Any], config_root: Path, llm_client: Any = None
) -> GeneralistAgent:
    """按导航配置的 `world`（支撑面）与 `configs/task/generalist.yaml`（词表、常识）组装通用能力层。"""
    from emb_core.geometry import Transform
    from emb_mapping.rgbd_detector import DetectorConfig, ObjectCatalog, RgbdObjectDetector

    world_cfg = dict(nav_cfg.get("world") or {})
    if not world_cfg.get("surfaces"):
        raise ConfigError("通用能力层需要导航配置中的 world.surfaces（支撑面）")
    world = SceneGraph.from_config(world_cfg)
    vocab_path = config_root / "task" / f"{world_cfg.get('vocabulary', 'generalist')}.yaml"
    vocab = Vocabulary.from_dict(load_yaml(vocab_path))
    surface_place = {s.id: s.place for s in world.surfaces.values() if s.place}

    per = dict(nav_cfg.get("perception", {}))
    cat_path = config_root / "perception" / f"{per.get('catalog', 'living_room_objects')}.yaml"
    catalog = (
        ObjectCatalog.from_dict(load_yaml(cat_path)) if cat_path.is_file() else ObjectCatalog()
    )
    cam_frame = agent.platform.camera_frame if agent.platform is not None else "head_cam"
    seg = RgbdObjectDetector(
        catalog,
        lambda: Transform.from_matrix(agent.frames.T_map(cam_frame)),
        DetectorConfig(**dict(per.get("detector", {}))),
    )
    labeler = make_labeler(per.get("labeler"))
    from emb_mapping.color_calibration import ColorCorrection

    detector = OpenVocabDetector(
        seg,
        catalog,
        labeler,
        tuple(sorted(set(vocab.categories.values()))),
        color_correction=ColorCorrection.from_dict(per.get("color_correction")),
    )
    parser: Any = LLMIntentParser(llm_client) if llm_client is not None else RuleIntentParser()
    compiler = GeneralistCompiler(vocab, surface_place)
    g = GeneralistAgent(agent, world, detector, compiler, parser)

    # 让底层操作技能认识场景图实例：位置 / 尺寸按实例 id 查
    manip = agent.manip
    old_locate = manip.locate

    def locate(label: str) -> np.ndarray | None:
        o = world.objects.get(label)
        return o.position_m.copy() if o is not None else old_locate(label)

    def dims(label: str) -> np.ndarray | None:
        o = world.objects.get(label)
        return np.asarray(o.attributes.dims_m) if o is not None and o.attributes else None

    manip.locate = locate
    manip.object_dims = dims
    agent.locate = locate  # 停靠微调也用实例位置
    base_params = manip.grasp_params

    def grasp_params(label: str) -> tuple[float, float, float]:
        gh, ah, lh = base_params(label)
        return (g.grasp_override.get(label, gh), ah, lh)

    manip.grasp_params = grasp_params
    attach_interaction(g, world_cfg)
    # 产业级清单 1.4 / 1.7：物体跟踪（perception.tracking，默认开）、多子句排序用的符号规划（默认开）
    if per.get("tracking", True):
        from emb_mapping.object_tracker import ObjectTracker

        g.tracker = ObjectTracker()
    from emb_task.symbolic import household_domain

    g.symbolic = household_domain()
    # 抓取质量参与排序、底盘选位参与"换站位"恢复（perception.grasp_quality / perception.base_placement，默认关）
    g.grasp_quality = bool(per.get("grasp_quality", False))
    g.base_placement = bool(per.get("base_placement", False))
    # 已知物体模型点云（可选）：configs/perception/models/<类别>.npy（N×3，物体坐标系）→ 6D 位姿估计
    mdir = config_root / "perception" / "models"
    if mdir.is_dir():
        for f in sorted(mdir.glob("*.npy")):
            try:
                g.models[f.stem] = np.load(f, allow_pickle=False)
            except (OSError, ValueError):
                _log.warning("物体模型读取失败：%s", f)
    agent.generalist = g
    return g


def attach_interaction(g: GeneralistAgent, world_cfg: Mapping[str, Any]) -> GeneralistAgent:
    """可交互部件（抽屉 / 门 / 按钮）与双臂搬运。部件在导航配置 `world.parts` 中登记（真机建图时测量）：

    parts:
      drawer_1: {kind: drawer, handle_m: [x, y, z], axis: [-1, 0, 0], max_open: 0.25,
                 surface: counter, names: [抽屉, 柜台抽屉]}
      door_1:   {kind: door, handle_m: [...], hinge_m: [...], axis: [0, 0, 1], max_open: 1.4, names: [柜门]}
      light:    {kind: button, point_m: [x, y, z], normal: [0, 0, 1], place: counter, names: [灯, 开关]}
    """
    from emb_skills.articulated import Articulated
    from emb_skills.bimanual import BimanualSkills
    from emb_skills.interaction import InteractionSkills

    manip = g.agent.manip
    g.interaction = InteractionSkills(manip)
    if len(manip.arms) >= 2:
        g.bimanual = BimanualSkills(manip)
    for pid, d in dict(world_cfg.get("parts") or {}).items():
        try:
            kind = str(d["kind"])
            names = tuple(str(n) for n in d.get("names", ()))
            if kind == "button":
                g.buttons[str(pid)] = {
                    "point": [float(v) for v in d["point_m"]],
                    "normal": [float(v) for v in d.get("normal", (0, 0, 1))],
                    "names": names,
                    "place": str(d.get("place", "")),
                }
                continue
            if kind not in ("drawer", "door"):
                raise ValueError(f"未知部件类型 {kind}")
            part = Articulated(
                str(pid),
                kind,
                np.asarray(d["handle_m"], float),
                np.asarray(d["axis"], float),
                np.asarray(d["hinge_m"], float) if d.get("hinge_m") is not None else None,
                float(d.get("max_open", 0.3 if kind == "drawer" else 1.4)),
                float(d.get("opening", 0.0)),
                str(d.get("surface", "")),
                names,
                str(d.get("place", "")),
            )
            g.world.articulated[str(pid)] = part
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"部件 {pid} 配置错误：{exc}") from exc
    return g


def attach_learning(g: GeneralistAgent, data_dir: Path) -> GeneralistAgent:
    """接入长期记忆（G5）、抓法历史（G4）与数据引擎（G6），状态持久化到 `data_dir`（本机）。"""
    from emb_data.data_engine import DataEngine
    from emb_mapping.memory import PlacementMemory
    from emb_skills.grasp_planner import GraspMemory

    d = Path(data_dir)
    g.memory_path = d / "memory" / "placement.json"
    g.memory = PlacementMemory.load(g.memory_path)
    g.grasp_memory_path = d / "memory" / "grasps.json"
    g.grasp_memory_path.parent.mkdir(parents=True, exist_ok=True)
    g.grasp_memory = GraspMemory.load(g.grasp_memory_path)
    g.data_engine = DataEngine(d / "data_engine" / "index.jsonl")

    def on_change(category: str, surface: str, stamp_s: float) -> None:
        g.memory.observe(category, surface, stamp_s)

    g.world.on_surface_change = on_change
    vocab_prior = g.compiler.vocab.likely_surfaces

    def order(category: str | None) -> list[str]:
        prior = list(vocab_prior.get(category or "*", vocab_prior.get("*", [])))
        if not category:
            return prior
        return g.memory.likely(
            category, g.agent.session.clock.now_s(), prior, surfaces=list(g.world.surfaces)
        )

    g.compiler.search_order = order
    return g


class FloorNavigator:
    """多楼层导航（能力盘点 §不具备 5）：跨层时走到换乘点 → 提示人帮忙（电梯 / 搬运）→ 等"到了" →
    切换该层地图并在换乘点重定位 → 继续导航。

    `confirm()` 由服务在用户说"到了" / 点"已到达"时调用；`wait_s` 内没确认 → 失败（`transition: timeout`）。
    """

    def __init__(self, agent: Any, floors: Any, load_grid: Any, wait_s: float = 600.0) -> None:
        import threading

        self.agent = agent
        self.floors = floors
        self.load_grid = load_grid  # (map_yaml) -> OccupancyGrid
        self.wait_s = float(wait_s)
        self._arrived = threading.Event()

    def confirm(self) -> None:
        self._arrived.set()

    def _switch(self, floor: str, port: str) -> SkillResult:
        from emb_apps.product import swap_static_map

        f = self.floors.floors[floor]
        grid = self.load_grid(f.map_yaml)

        class _Svc:  # swap_static_map 只需要 agent
            agent = self.agent

        swap_static_map(_Svc(), grid)
        self.agent.places.clear()
        self.agent.places.update(f.places)
        self.floors.current = floor
        loc = self.agent.localizer
        if loc is None:
            return SkillResult(SkillStatus.SUCCEEDED, "switched")
        p = f.places[port]
        loc.set_pose(p)
        ok = bool(loc.relocalize([p]))
        return SkillResult(
            SkillStatus.SUCCEEDED if ok else SkillStatus.FAILED,
            "switched" if ok else "relocalize_failed",
        )

    def go(self, place: str, floor: str | None = None) -> SkillResult:
        try:
            legs = self.floors.route(place, floor)
        except PlanningError as exc:
            return SkillResult(SkillStatus.FAILED, f"no_path: {exc}")
        for leg in legs:
            if leg.action == "navigate_to":
                r: SkillResult = self.agent.navigate(leg.arg)
                if not r.ok:
                    return r
            elif leg.action == "transition":
                self._arrived.clear()
                self.agent.say(self.floors.transition_prompt(leg))
                self.agent.emit("floor_transition", target=leg.arg)
                if not self._arrived.wait(self.wait_s):
                    return SkillResult(SkillStatus.FAILED, "transition: timeout")
            elif leg.action == "relocalize":
                r = self._switch(leg.floor, leg.arg)
                if not r.ok:
                    return r
        return SkillResult(SkillStatus.SUCCEEDED, "reached")


def attach_learned_pick(
    g: GeneralistAgent, session: Any, config_root: Path, data_dir: Path, cfg: Mapping[str, Any]
) -> GeneralistAgent:
    """学习型抓取（能力盘点 §不具备 2）：策略注册表选版本（稳定 / 灰度），失败时解析抓取兜底。

    实验配置：
        learned_pick: {enabled: true, arm: right, registry: <路径，默认 $EMB_DATA_DIR/policies/registry.json>,
                       policy: {type: lerobot, policy_class: act, ...}}   # artifact 覆盖 pretrained_path
    注册新模型：`PolicyRegistry.register(PolicyVersion("pick", "act-v3", artifact=...))` → 离线门禁 → 灰度。
    """
    from emb_policies.policy_registry import PolicyRegistry
    from emb_skills.learned import LearnedSkill

    reg = PolicyRegistry(
        Path(str(cfg.get("registry") or (data_dir / "policies" / "registry.json")))
    )
    base_policy = dict(cfg.get("policy") or {})
    cache: dict[str, Any] = {}

    def factory(v: Any) -> Any:
        if v.version not in cache:
            pc = dict(base_policy)
            pc.setdefault("type", "lerobot")
            pc["pretrained_path"] = v.artifact
            cache[v.version] = session.registry.create("policy", pc, session.ctx)
        return cache[v.version]

    arm = str(cfg.get("arm") or next(iter(g.agent.manip.arms)))
    hc = g.agent.manip.holding_check

    def success(_obs: Any) -> bool:
        return bool(hc(arm, "")) if hc is not None else False

    def fallback(args: Mapping[str, Any]) -> SkillResult:
        r: SkillResult = g.agent.pick(str(args["object"]))
        return r

    g.learned_pick = LearnedSkill(
        "pick",
        session.robot,
        session.safety,
        session.clock,
        session.loop,
        reg,
        factory,
        success,
        fallback,
        task_key=lambda: g.task_id or "adhoc",
        arm=arm,
    )
    return g


def save_learning(g: Any) -> None:
    mem, path = getattr(g, "memory", None), getattr(g, "memory_path", None)
    if mem is not None and path is not None:
        try:
            mem.save(path)
        except OSError:
            pass


def reset_generalist(g: GeneralistAgent, start: Pose2D | None = None) -> None:
    g.world.clear()
    g.world.history.clear()
    g.origin.clear()
    g.holding_id.clear()
    g.pending = None
    g.monitor.violations.clear()
