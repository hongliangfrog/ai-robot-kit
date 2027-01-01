"""抓取候选生成与评分（差距 §2 操作技能）：从"只会正上方抓"到"按物体形状选抓法，失败换下一个"。

产业界做法（GraspNet / AnyGrasp / Contact-GraspNet 的解析版前身，Dex-Net 的"候选 + 评分"范式）：

1. **生成**：按物体尺寸与形状生成候选抓取：
   - 顶抓（从上往下，手腕绕竖直轴转若干角度，让夹爪闭合方向对准物体短边）；
   - 侧抓（高的物体：从机器人一侧水平接近，抓中上部）；
   - 每个候选有接近方向、抓取点、所需夹爪开度；
2. **过滤**：夹爪最大开度装不下 → 丢弃；抓取点 / 接近点 IK 不可达 → 丢弃；接近路径碰撞 → 丢弃；
3. **评分**：可达性余量 + 与物体短边的对齐度 + 碰撞余量 + 该物体类别 / 抓法的历史成功率（贝叶斯平滑）；
4. **失败学习**：`GraspMemory.report(key, ok)` 更新历史，同类物体下次优先选成功率高的抓法。

候选按分数排序返回；`ManipulationSkills` 失败后取下一个候选（替代以前"只换抓取高度"的恢复）。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from emb_core.types import FloatArray


@dataclass(frozen=True)
class GraspCandidate:
    kind: str  # top / side
    position: FloatArray  # 抓取点（世界系）
    approach: FloatArray  # 接近方向（单位向量，指向物体）
    yaw_rad: float  # 手腕绕接近方向的转角（顶抓：闭合方向在水平面的朝向）
    opening_m: float  # 所需夹爪开度
    pre_grasp: FloatArray  # 接近起点
    lift: FloatArray  # 抓起后抬到的点
    score: float = 0.0
    reasons: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        """历史统计用的抓法标识（与具体位置无关）。"""
        return f"{self.kind}:{int(round(math.degrees(self.yaw_rad) / 45.0)) * 45 % 180}"


@dataclass(frozen=True)
class GraspConfig:
    max_opening_m: float = 0.055  # SO-101 夹爪最大开度（按实物标定）
    min_opening_m: float = 0.008
    finger_depth_m: float = 0.02  # 指尖可用深度
    approach_m: float = 0.08
    lift_m: float = 0.10
    top_yaws: int = 4  # 顶抓的手腕角度数（0 / 45 / 90 / 135°）
    side_min_height_m: float = 0.05  # 物体高于此值才生成侧抓
    table_clearance_m: float = 0.012  # 抓取点离台面的最小高度（指尖不能戳到台面）
    w_reach: float = 1.0
    w_align: float = 1.0
    w_clear: float = 1.0
    w_history: float = 1.5


@dataclass
class GraspMemory:
    """抓法历史成功率：{类别: {抓法 key: [成功, 尝试]}}，Beta(1, 1) 平滑。可存盘。"""

    stats: dict[str, dict[str, list[int]]] = field(default_factory=dict)

    def rate(self, category: str, key: str) -> float:
        s, n = self.stats.get(category, {}).get(key, [0, 0])
        return (s + 1.0) / (n + 2.0)

    def report(self, category: str, key: str, ok: bool) -> None:
        rec = self.stats.setdefault(category, {}).setdefault(key, [0, 0])
        rec[0] += int(ok)
        rec[1] += 1

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.stats, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    @staticmethod
    def load(path: str | Path) -> GraspMemory:
        p = Path(path)
        return (
            GraspMemory(json.loads(p.read_text(encoding="utf-8"))) if p.is_file() else GraspMemory()
        )


def generate(
    center: FloatArray,
    dims_m: Sequence[float],
    support_z: float,
    robot_xy: Sequence[float],
    cfg: GraspConfig | None = None,
    yaw_obj_rad: float = 0.0,
) -> list[GraspCandidate]:
    """生成候选。`dims_m` = (水平长边, 水平短边, 高)；`yaw_obj_rad` = 长边在水平面的朝向（未知时 0）。"""
    c = cfg or GraspConfig()
    p = np.asarray(center, float)
    L, S, H = (float(v) for v in dims_m)
    out: list[GraspCandidate] = []
    down = np.array([0.0, 0.0, -1.0])
    # 顶抓：抓取点在物体中心、高度取 max(台面 + 余量, 顶面 - 指深)
    top_z = support_z + H
    gz = max(support_z + c.table_clearance_m, top_z - c.finger_depth_m, p[2] - H / 4)
    for k in range(c.top_yaws):
        yaw = math.pi * k / c.top_yaws
        # yaw = 夹爪闭合方向在水平面的朝向；物体长边朝向 yaw_obj_rad。
        # 闭合方向上物体的投影宽度：沿长边闭合（rel = 0）→ L，垂直长边（rel = 90°）→ S
        rel = (yaw - yaw_obj_rad) % math.pi
        width = abs(L * math.cos(rel)) + abs(S * math.sin(rel)) if L > S else S
        width = min(width, math.hypot(L, S))
        g = np.array([p[0], p[1], gz])
        out.append(
            GraspCandidate(
                "top", g, down, yaw, width, g - down * c.approach_m, g + np.array([0, 0, c.lift_m])
            )
        )
    # 侧抓：高的物体，从机器人方向水平接近，抓中上部
    if c.side_min_height_m <= H:
        d = np.array([p[0] - robot_xy[0], p[1] - robot_xy[1], 0.0])
        nd = float(np.linalg.norm(d))
        if nd > 1e-6:
            d /= nd
            for off in (0.0, math.radians(30), -math.radians(30)):
                ca, sa = math.cos(off), math.sin(off)
                a = np.array([ca * d[0] - sa * d[1], sa * d[0] + ca * d[1], 0.0])
                g = np.array([p[0], p[1], support_z + max(c.table_clearance_m + 0.01, 0.6 * H)])
                out.append(
                    GraspCandidate(
                        "side",
                        g,
                        a,
                        math.atan2(a[1], a[0]),
                        S,
                        g - a * c.approach_m,
                        g + np.array([0, 0, c.lift_m]),
                    )
                )
    return out


def score(
    cands: Sequence[GraspCandidate],
    category: str,
    cfg: GraspConfig | None = None,
    reach: Callable[[GraspCandidate], float | None] | None = None,
    clearance: Callable[[GraspCandidate], float] | None = None,
    memory: GraspMemory | None = None,
) -> list[GraspCandidate]:
    """过滤 + 评分，按分数降序返回。

    - `reach(c)`：可达性余量（0 ~ 1，例如 IK 残差 / 关节限位余量换算），None = 不可达；
    - `clearance(c)`：接近路径到环境的最小距离（米），< 0 = 碰撞；
    - `memory`：历史成功率。
    """
    c = cfg or GraspConfig()
    out = []
    for g in cands:
        why = []
        if g.opening_m > c.max_opening_m:
            continue  # 夹爪装不下
        if g.opening_m < c.min_opening_m:
            continue
        r = 1.0 if reach is None else reach(g)
        if r is None:
            continue
        cl = 0.05 if clearance is None else float(clearance(g))
        if cl < 0.0:
            continue
        align = 1.0 - g.opening_m / c.max_opening_m  # 开度越小（夹短边）越稳
        hist = memory.rate(category, g.key) if memory is not None else 0.5
        s = (
            c.w_reach * float(r)
            + c.w_align * align
            + c.w_clear * min(cl / 0.05, 1.0)
            + c.w_history * hist
        )
        why.append(f"reach={float(r):.2f} align={align:.2f} clear={cl:.3f} hist={hist:.2f}")
        out.append(
            GraspCandidate(
                g.kind,
                g.position,
                g.approach,
                g.yaw_rad,
                g.opening_m,
                g.pre_grasp,
                g.lift,
                float(s),
                tuple(why),
            )
        )
    return sorted(out, key=lambda g: -g.score)
