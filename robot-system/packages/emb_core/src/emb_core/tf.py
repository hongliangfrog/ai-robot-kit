"""坐标变换树（平台缺口 G2，ROS tf2 的语义）。

    tf = TfTree(buffer_s=10.0)
    tf.set_static("base_link", "head_camera", T)              # 父 → 子（T_parent_child）
    tf.set("map", "odom", T_map_odom, stamp)                   # 动态变换（带时间戳）
    tf.set("odom", "base_link", T_odom_base, stamp)
    T = tf.lookup("map", "head_camera", stamp)                 # T_map_camera
    p_map = tf.transform_point("map", "head_camera", p_cam, stamp)

- 每个子帧只有一个父帧（树）；设置导致环 → `ValueError`；换父帧 → `ValueError`（防止配置错误悄悄覆盖）；
- 动态变换按时间戳缓存 `buffer_s` 秒；查询时刻在两样本之间 → 平移线性、旋转 slerp 插值；
  超出缓存范围 → `LookupError`（外推 ≤ `max_extrapolation_s` 时用最近样本）；`stamp=None` → 最新；
- `from_urdf(model, joint_positions)`：把 URDF 的固定关节注册为静态变换，可动关节按给定角度注册（动态）。
"""

from __future__ import annotations

import bisect
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.geometry import Transform, quat_to_matrix
from emb_core.trajectory import slerp


@dataclass
class _Edge:
    parent: str
    static: bool
    stamps: list[float] = field(default_factory=list)
    values: list[Transform] = field(default_factory=list)


class TfTree:
    def __init__(self, buffer_s: float = 10.0, max_extrapolation_s: float = 0.05) -> None:
        self.buffer_s = float(buffer_s)
        self.max_extrapolation_s = float(max_extrapolation_s)
        self._edges: dict[str, _Edge] = {}  # child → edge
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- 写入

    def _check_parent(self, parent: str, child: str, static: bool) -> _Edge:
        if parent == child:
            raise ValueError("父帧与子帧相同")
        e = self._edges.get(child)
        if e is not None:
            if e.parent != parent:
                raise ValueError(f"帧 {child} 已有父帧 {e.parent}，不能改为 {parent}")
            if e.static != static:
                raise ValueError(f"帧 {child} 的变换不能在静态 / 动态之间切换")
            return e
        cur: str | None = parent  # 环检测：parent 的祖先链里不能有 child
        while cur is not None:
            if cur == child:
                raise ValueError(f"设置 {parent} → {child} 会形成环")
            pe = self._edges.get(cur)
            cur = pe.parent if pe is not None else None
        e = _Edge(parent, static)
        self._edges[child] = e
        return e

    def set_static(self, parent: str, child: str, T: Transform) -> None:
        with self._lock:
            e = self._check_parent(parent, child, True)
            e.stamps, e.values = [0.0], [T]

    def set(self, parent: str, child: str, T: Transform, stamp: float) -> None:
        with self._lock:
            e = self._check_parent(parent, child, False)
            s = float(stamp)
            i = bisect.bisect_right(e.stamps, s)
            e.stamps.insert(i, s)
            e.values.insert(i, T)
            cut = bisect.bisect_left(e.stamps, e.stamps[-1] - self.buffer_s)
            if cut > 0:
                del e.stamps[:cut], e.values[:cut]

    # ---------------------------------------------------------------- 查询

    def frames(self) -> list[str]:
        with self._lock:
            out = set(self._edges)
            out |= {e.parent for e in self._edges.values()}
        return sorted(out)

    def parent(self, frame: str) -> str | None:
        e = self._edges.get(frame)
        return e.parent if e is not None else None

    def _edge_at(self, child: str, e: _Edge, stamp: float | None) -> Transform:
        if e.static or stamp is None:
            return e.values[-1]
        st = e.stamps
        if stamp <= st[0]:
            if st[0] - stamp <= self.max_extrapolation_s:
                return e.values[0]
            raise LookupError(
                f"{e.parent} → {child}：时刻 {stamp:.3f} 早于缓存（最早 {st[0]:.3f}）"
            )
        if stamp >= st[-1]:
            if stamp - st[-1] <= self.max_extrapolation_s:
                return e.values[-1]
            raise LookupError(
                f"{e.parent} → {child}：时刻 {stamp:.3f} 晚于最新数据 {st[-1]:.3f}（需要外推）"
            )
        i = bisect.bisect_right(st, stamp)
        t0, t1 = st[i - 1], st[i]
        a, b = e.values[i - 1], e.values[i]
        u = (stamp - t0) / (t1 - t0) if t1 > t0 else 0.0
        q = slerp(a.quat_xyzw(), b.quat_xyzw(), u)
        p = (1 - u) * a.translation_m + u * b.translation_m
        return Transform(quat_to_matrix(q), p)

    def _to_root(self, frame: str, stamp: float | None) -> tuple[list[str], Transform]:
        """frame 到其根帧的变换 T_root_frame，以及路径上的帧（从 frame 到根）。"""
        chain = [frame]
        T = Transform.identity()
        cur = frame
        while cur in self._edges:
            e = self._edges[cur]
            T = self._edge_at(cur, e, stamp) @ T
            cur = e.parent
            chain.append(cur)
        return chain, T

    def lookup(self, target: str, source: str, stamp: float | None = None) -> Transform:
        """T_target_source（把 source 系中的点变换到 target 系）。"""
        if target == source:
            return Transform.identity()
        with self._lock:
            ca, Ta = self._to_root(target, stamp)
            cb, Tb = self._to_root(source, stamp)
        if ca[-1] != cb[-1]:
            raise LookupError(f"{target} 与 {source} 不在同一棵变换树上")
        return Ta.inverse() @ Tb

    def can_transform(self, target: str, source: str, stamp: float | None = None) -> bool:
        try:
            self.lookup(target, source, stamp)
            return True
        except LookupError:
            return False

    def transform_point(
        self, target: str, source: str, p: Any, stamp: float | None = None
    ) -> np.ndarray:
        return np.asarray(self.lookup(target, source, stamp).apply(np.asarray(p, float)))

    # ---------------------------------------------------------------- URDF

    def load_urdf(
        self, model: Any, joint_positions: Mapping[str, float] | None = None, stamp: float = 0.0
    ) -> None:
        """URDF 固定关节 → 静态变换；可动关节按 `joint_positions` 注册为动态变换（缺省 0）。"""
        from emb_core.geometry import axis_angle_to_matrix

        qs = dict(joint_positions or {})
        for j in model.joints.values():
            if j.type == "fixed":
                self.set_static(j.parent, j.child, j.origin)
            else:
                R = axis_angle_to_matrix(np.asarray(j.axis, float), float(qs.get(j.name, 0.0)))
                self.set(j.parent, j.child, j.origin @ Transform(R, np.zeros(3)), stamp)

    def update_joints(self, model: Any, joint_positions: Mapping[str, float], stamp: float) -> None:
        from emb_core.geometry import axis_angle_to_matrix

        for name, q in joint_positions.items():
            j = model.joints.get(name)
            if j is None or j.type == "fixed":
                continue
            R = axis_angle_to_matrix(np.asarray(j.axis, float), float(q))
            self.set(j.parent, j.child, j.origin @ Transform(R, np.zeros(3)), stamp)
