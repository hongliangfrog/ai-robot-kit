"""数据质量检查（方案 9.1.4）。

| 检查 | 标准（默认值，可在配置中调整） | 代码 |
|---|---|---|
| 丢帧 | 帧间隔 > 1.5 / fps 视为丢帧，丢帧率 < 1% | `dropped_frames` |
| 重复帧 | 时间戳不严格递增 | `non_monotonic` |
| 观测-动作时间差 | abs(action_stamp - timestamp) ≤ 阈值 | `action_lag` |
| 关节速度突变 | 单帧关节变化 > max_joint_step_rad | `joint_jump` |
| 长时间静止 | 连续静止 > max_idle_s | `idle` |
| 超出限位 | 状态超出 [lower, upper] | `out_of_limits` |
| 图像过暗 / 过曝 | 平均亮度 < dark 或 > bright | `too_dark` / `too_bright` |
| 图像时间戳 | 相机帧与观测时间差 > 阈值 | `camera_lag` |
| 多相机同步 | 两台相机同一帧的时间差 > 阈值（默认 33 ms） | `camera_skew` |
| 元数据 | 必填字段为空 | `meta_incomplete` |

`error` 级问题默认剔除该 episode；`warning` 只提示。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_data.episode import Episode


@dataclass(frozen=True)
class QualityThresholds:
    max_drop_rate: float = 0.01
    max_action_lag_s: float = 0.05
    max_joint_step_rad: float = 0.35
    idle_eps_rad: float = 1e-3
    max_idle_s: float = 3.0
    dark_mean: float = 20.0
    bright_mean: float = 235.0
    max_camera_lag_s: float = 0.033
    max_camera_skew_s: float = 0.033
    lower_rad: Sequence[float] | None = None
    upper_rad: Sequence[float] | None = None
    required_meta: tuple[str, ...] = ("task", "object_id", "position_id", "operator")

    @staticmethod
    def from_dict(d: dict[str, Any]) -> QualityThresholds:
        params = dict(d)
        if "required_meta" in params:
            params["required_meta"] = tuple(params["required_meta"])
        return QualityThresholds(**params)


@dataclass(frozen=True)
class Issue:
    code: str
    severity: str  # "error" | "warning"
    message: str


@dataclass
class QualityReport:
    episode_id: str
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def add(self, code: str, severity: str, message: str) -> None:
        self.issues.append(Issue(code, severity, message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "ok": self.ok,
            "issues": [
                {"code": i.code, "severity": i.severity, "message": i.message} for i in self.issues
            ],
            "stats": dict(self.stats),
        }


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def check_episode(ep: Episode, th: QualityThresholds | None = None) -> QualityReport:
    """检查一个 episode。"""
    th = th or QualityThresholds()
    rep = QualityReport(ep.meta.episode_id)
    n = ep.num_frames
    fps = ep.meta.fps
    rep.stats["num_frames"] = float(n)
    if n < 2:
        rep.add("too_short", "error", f"只有 {n} 帧")
        return rep

    # 时间戳
    dt = np.diff(ep.timestamp_s)
    if np.any(dt <= 0):
        rep.add(
            "non_monotonic", "error", f"{int(np.sum(dt <= 0))} 处时间戳不递增（重复帧或时钟倒退）"
        )
    period = 1.0 / fps
    dropped = int(np.sum(np.maximum(0, np.round(dt / period) - 1)[dt > 1.5 * period]))
    drop_rate = dropped / (n + dropped)
    rep.stats["drop_rate"] = drop_rate
    rep.stats["duration_s"] = float(ep.timestamp_s[-1] - ep.timestamp_s[0])
    if drop_rate > th.max_drop_rate:
        rep.add(
            "dropped_frames",
            "error",
            f"丢帧率 {drop_rate:.2%} > {th.max_drop_rate:.2%}（约 {dropped} 帧）",
        )

    lag = np.abs(ep.action_stamp_s - ep.timestamp_s)
    rep.stats["max_action_lag_s"] = float(lag.max())
    if float(lag.max()) > th.max_action_lag_s:
        rep.add("action_lag", "error", f"观测-动作最大时间差 {lag.max() * 1e3:.1f} ms")

    # 关节轨迹
    for key, q in ep.states.items():
        step = np.abs(np.diff(q, axis=0))
        max_step = float(step.max()) if step.size else 0.0
        rep.stats[f"max_joint_step_rad/{key}"] = max_step
        if max_step > th.max_joint_step_rad:
            frame = int(np.unravel_index(np.argmax(step), step.shape)[0]) + 1
            rep.add("joint_jump", "error", f"state/{key} 第 {frame} 帧关节突变 {max_step:.3f} rad")
        idle = np.all(step < th.idle_eps_rad, axis=1)
        idle_s = _longest_run(idle) * period
        rep.stats[f"max_idle_s/{key}"] = idle_s
        if idle_s > th.max_idle_s:
            rep.add("idle", "warning", f"state/{key} 连续静止 {idle_s:.1f} s（操作者犹豫或停顿）")
        if (
            th.lower_rad is not None
            and th.upper_rad is not None
            and len(th.lower_rad) == q.shape[1]
        ):
            lo = np.asarray(th.lower_rad)
            hi = np.asarray(th.upper_rad)
            if np.any(q < lo) or np.any(q > hi):
                rep.add("out_of_limits", "error", f"state/{key} 超出关节限位")

    # 图像
    for cam, imgs in ep.images.items():
        # 抽样计算亮度，避免在长 episode 上全量计算
        idx = np.linspace(0, n - 1, num=min(n, 20)).astype(int)
        means = imgs[idx].reshape(len(idx), -1).mean(axis=1)
        rep.stats[f"brightness_mean/{cam}"] = float(means.mean())
        if float(means.min()) < th.dark_mean:
            rep.add("too_dark", "warning", f"{cam} 存在过暗帧（最低平均亮度 {means.min():.0f}）")
        if float(means.max()) > th.bright_mean:
            rep.add("too_bright", "warning", f"{cam} 存在过曝帧（最高平均亮度 {means.max():.0f}）")
        cam_lag = np.abs(ep.image_stamps_s[cam] - ep.timestamp_s)
        rep.stats[f"max_camera_lag_s/{cam}"] = float(cam_lag.max())
        if float(cam_lag.max()) > th.max_camera_lag_s:
            rep.add("camera_lag", "error", f"{cam} 与观测最大时间差 {cam_lag.max() * 1e3:.1f} ms")

    # 多相机同步（方案 6.4.3：相机间时间差 < 1 个控制周期）
    cams = list(ep.image_stamps_s)
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            a, b = cams[i], cams[j]
            skew = np.abs(ep.image_stamps_s[a] - ep.image_stamps_s[b])
            rep.stats[f"max_camera_skew_s/{a}-{b}"] = float(skew.max())
            if float(skew.max()) > th.max_camera_skew_s:
                rep.add(
                    "camera_skew",
                    "error",
                    f"{a} 与 {b} 最大时间差 {skew.max() * 1e3:.1f} ms（> {th.max_camera_skew_s * 1e3:.0f} ms）",
                )

    # 元数据
    empty = [k for k in th.required_meta if not getattr(ep.meta, k, "")]
    if empty:
        rep.add("meta_incomplete", "error", f"元数据字段为空：{empty}")
    return rep
