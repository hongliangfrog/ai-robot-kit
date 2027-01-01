"""手臂工作区人员入侵：把头部深度相机接到 `emb_safety.arm_zone.ArmZoneMonitor`（产品待办 P2 接入主链路）。

每次 `step()`（服务监控线程 5 ~ 10 Hz 调用）：
1. 读头部 RGB-D，按 `T_world_cam` 投成世界系点云（隔 `stride` 像素采样，控制计算量）；
2. 肩部位置 = 各手臂基座在世界系的水平位置；TCP = 正运动学；手臂连杆点 = 各关节原点（排除自身）；
3. 已知台面（场景图 `surfaces`）做成薄盒排除；场景图里的物体（含手里拿着的）做成小盒排除；
4. 倍率通过 `SafetyChain.set_speed_scale(..., source="arm_zone")` 施加到**所有手臂**（只能收紧）；
   倍率为 0（有人手在 TCP 15 cm 内）时额外把事件告诉服务（语音"请把手拿开"）。

只在手臂可能运动时有意义：服务在 WORKING 状态时才调用；空闲时恢复倍率 1。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from emb_safety.arm_zone import ArmZoneConfig, ArmZoneMonitor


def _cloud(frame: Any, T: Any, stride: int, max_range: float) -> np.ndarray:
    if frame.depth_m is None or frame.intrinsics is None:
        return np.zeros((0, 3))
    k = frame.intrinsics
    d = np.asarray(frame.depth_m, float)[::stride, ::stride]
    h, w = np.asarray(frame.depth_m).shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    ok = (d > 0.05) & (d < max_range)
    z = d[ok]
    pc = np.stack([(us[ok] - k.cx) / k.fx * z, (vs[ok] - k.cy) / k.fy * z, z], axis=1)
    return np.asarray(T.apply(pc))


class ArmGuard:
    def __init__(
        self,
        agent: Any,
        config: ArmZoneConfig | None = None,
        stride: int = 4,
        max_range_m: float = 1.5,
        on_block: Callable[[float], None] | None = None,
        say_every_s: float = 6.0,
    ) -> None:
        self.agent = agent
        self.stride = int(stride)
        self.max_range = float(max_range_m)
        self.on_block = on_block
        self.say_every_s = float(say_every_s)
        self._last_say = -1e9
        self.lang = "zh"
        self.monitor = ArmZoneMonitor(config or ArmZoneConfig(), apply_scale=self._apply)

    def _apply(self, scale: float) -> None:
        for ch in self.agent.session.safety.values():
            fn = getattr(ch, "set_speed_scale", None)
            if callable(fn):
                fn(scale, source="arm_zone")

    def release(self) -> None:
        """空闲 / 停用时恢复（本来源回到 1.0）。"""
        self._apply(1.0)

    def _geometry(self) -> tuple[list[list[float]], list[list[float]], np.ndarray]:
        m = self.agent.manip
        obs = self.agent.session.robot.read_observation()
        shoulders, tcps, links = [], [], []
        for arm, model in m.arms.items():
            T = np.asarray(m.arm_frame(arm))
            shoulders.append([float(T[0, 3]), float(T[1, 3])])
            q = np.asarray(obs.joint(arm).position_rad, float)[: model.n_chain]
            tcp = (T @ np.append(model.chain.tcp_position_m(q), 1.0))[:3]
            tcps.append(tcp.tolist())
            # 连杆：基座 → TCP 的直线采样（近似；排除手臂自身点）
            for s in np.linspace(0.0, 1.0, 8):
                links.append((T[:3, 3] * (1 - s) + tcp * s).tolist())
        return shoulders, tcps, np.asarray(links, float)

    def _known_boxes(self) -> list[tuple[list[float], list[float]]]:
        g = getattr(self.agent, "generalist", None)
        boxes: list[tuple[list[float], list[float]]] = []
        if g is None:
            return boxes
        for s in g.world.surfaces.values():
            x0, y0, x1, y1 = s.bounds_xy_m
            boxes.append(
                ([x0 - 0.03, y0 - 0.03, s.z_m - 0.05], [x1 + 0.03, y1 + 0.03, s.z_m + 0.02])
            )
        for o in g.world.objects.values():
            dims = o.attributes.dims_m if o.attributes is not None else (0.08, 0.08, 0.12)
            r = max(float(dims[0]), float(dims[1])) / 2 + 0.03
            p = o.position_m
            boxes.append(
                (
                    [p[0] - r, p[1] - r, p[2] - float(dims[2]) / 2 - 0.02],
                    [p[0] + r, p[1] + r, p[2] + float(dims[2]) / 2 + 0.03],
                )
            )
        return boxes

    def step(self) -> float:
        cam = self.agent.session.robot.cameras.get("head")
        if cam is None or self.agent.frames is None:
            return 1.0
        frame = cam.read()
        pts = _cloud(frame, self.agent.T_world_cam(), self.stride, self.max_range)
        shoulders, tcps, links = self._geometry()
        v = self.monitor.update(
            pts, shoulders, tcps, arm_points=links, known_boxes=self._known_boxes()
        )
        now = time.monotonic()
        if v.scale <= 0.0 and now - self._last_say >= self.say_every_s:
            self._last_say = now
            try:
                from emb_apps.i18n import t

                self.agent.say(t("hand_away", self.lang))
            except Exception:
                pass
            if self.on_block is not None:
                self.on_block(v.nearest_m)
        return v.scale
