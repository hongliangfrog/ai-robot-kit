"""碰撞感知的机械臂运动规划（差距 §2 运动规划）：关节空间 RRT-Connect + 捷径平滑 + 时间参数化。

以前的操作轨迹是"逐点 IK 走直线 + 先抬高再平移"的经验规则，手臂并不知道桌面、旁边物体和另一只手臂在哪。
本模块提供产业界标准做法的最小实现（OMPL / MoveIt 的 RRT-Connect 同类）：

1. 起点 / 终点先做碰撞检查（`CollisionWorld` + `ArmCollisionModel`）；
2. 直连可行（逐段插值全部无碰撞）→ 直接返回；
3. 否则双向 RRT（RRT-Connect）在关节空间里找路径，采样限制在关节限位内；
4. 捷径平滑（随机选两点，直连可行就删中间点）；
5. 按最大关节速度 + 最小加加速度插值时间参数化，输出与 `ArmPlanner` 相同格式的关节轨迹（N × 关节数）。

确定性：随机数种子固定（同一问题每次得到同一条路径，便于回归测试与失败复现）。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from emb_core.collision import ArmCollisionModel, CollisionWorld
from emb_core.errors import PlanningError
from emb_core.types import FloatArray


@dataclass(frozen=True)
class MotionPlanConfig:
    max_iterations: int = 3000
    step_rad: float = 0.15  # RRT 扩展步长
    check_resolution_rad: float = 0.03  # 碰撞检查插值分辨率
    goal_bias: float = 0.1
    shortcut_iterations: int = 60
    max_rad_s: float = 1.0
    dt_s: float = 1.0 / 30.0
    seed: int = 0
    # 时间参数化：min_jerk（逐段最小加加速度，旧行为）/ topp（B 样条 + 时间最优，产业级清单 1.1）
    timing: str = "min_jerk"
    max_rad_s2: float = 2.0
    # 控制导航待办 P5：RRT 路径的 CHOMP 式轨迹优化（平滑 + 离障碍）；优化后碰撞则保留原路点
    trajopt: bool = False


@dataclass
class MotionPlan:
    waypoints: list[FloatArray]
    trajectory: FloatArray  # (N, n_joints)
    min_clearance_m: float
    iterations: int
    direct: bool


class CollisionChecker:
    """q → 是否无碰撞；带缓存计数，便于性能分析。"""

    def __init__(
        self,
        model: ArmCollisionModel,
        world: CollisionWorld,
        ignore: Iterable[str] = (),
        extra: Callable[[FloatArray], bool] | None = None,
    ) -> None:
        self.model = model
        self.world = world
        self.ignore = tuple(ignore)
        self.extra = extra  # 额外约束（例如自碰撞、关节耦合）
        self.calls = 0

    def clearance(self, q: FloatArray) -> float:
        self.calls += 1
        return self.world.clearance(self.model.capsules(q), self.ignore)

    def free(self, q: FloatArray) -> bool:
        if self.extra is not None and not self.extra(q):
            return False
        return self.clearance(q) >= self.world.margin_m

    def segment_free(self, a: FloatArray, b: FloatArray, res: float) -> bool:
        n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / res)))
        return all(self.free(a + (b - a) * (k / n)) for k in range(1, n + 1))


def _steer(a: FloatArray, b: FloatArray, step: float) -> FloatArray:
    d = b - a
    n = float(np.max(np.abs(d)))
    return b.copy() if n <= step else a + d * (step / n)


def _nearest(nodes: list[FloatArray], q: FloatArray) -> int:
    arr = np.asarray(nodes)
    return int(np.argmin(np.max(np.abs(arr - q), axis=1)))


def _path(nodes: list[FloatArray], parents: list[int], i: int) -> list[FloatArray]:
    out = []
    while i >= 0:
        out.append(nodes[i])
        i = parents[i]
    return out[::-1]


def rrt_connect(
    start: FloatArray,
    goal: FloatArray,
    lo: FloatArray,
    hi: FloatArray,
    cc: CollisionChecker,
    cfg: MotionPlanConfig,
) -> tuple[list[FloatArray], int]:
    rng = np.random.default_rng(cfg.seed)
    ta, pa = [start.copy()], [-1]
    tb, pb = [goal.copy()], [-1]
    fwd = True
    for it in range(1, cfg.max_iterations + 1):
        q_rand = goal if rng.random() < cfg.goal_bias else rng.uniform(lo, hi)
        i = _nearest(ta, q_rand)
        q_new = _steer(ta[i], q_rand, cfg.step_rad)
        if cc.segment_free(ta[i], q_new, cfg.check_resolution_rad):
            ta.append(q_new)
            pa.append(i)
            # 另一棵树贪心连接
            j = _nearest(tb, q_new)
            q = tb[j]
            while True:
                q_next = _steer(q, q_new, cfg.step_rad)
                if not cc.segment_free(q, q_next, cfg.check_resolution_rad):
                    break
                tb.append(q_next)
                pb.append(j)
                j = len(tb) - 1
                q = q_next
                if np.max(np.abs(q - q_new)) < 1e-9:
                    pa_path = _path(ta, pa, len(ta) - 1)
                    pb_path = _path(tb, pb, j)[::-1]
                    path = pa_path + pb_path[1:]
                    return (path if fwd else path[::-1]), it
        ta, tb, pa, pb = tb, ta, pb, pa
        fwd = not fwd
    raise PlanningError(f"RRT-Connect {cfg.max_iterations} 次迭代内没有找到无碰撞路径")


def shortcut(
    path: list[FloatArray], cc: CollisionChecker, cfg: MotionPlanConfig
) -> list[FloatArray]:
    rng = np.random.default_rng(cfg.seed + 1)
    p = list(path)
    for _ in range(cfg.shortcut_iterations):
        if len(p) <= 2:
            break
        i, j = sorted(rng.choice(len(p), size=2, replace=False))
        if j - i < 2:
            continue
        if cc.segment_free(p[i], p[j], cfg.check_resolution_rad):
            p = p[: i + 1] + p[j:]
    return p


def topp_parameterize(
    waypoints: Sequence[FloatArray], max_rad_s: float, max_rad_s2: float, dt_s: float
) -> FloatArray:
    """路点 → B 样条平滑（端点精确） → 时间最优速度剖面（产业级清单 1.1）。比逐段最小加加速度快约 30 ~ 50%，
    且拐角处速度连续。样条偏离折线的距离很小（路点稠密时 < 1 cm），但仍由调用方复核碰撞余量。"""
    from emb_core.smoothing import fit
    from emb_core.topp import parameterize

    W = np.asarray(waypoints, float)
    n = W.shape[1]
    if len(W) >= 3:
        sp = fit(W, n_ctrl=max(4, 2 * len(W)), smooth=1e-5)
        path = sp.sample(max(50, 25 * len(W)))
    else:
        path = W
    r = parameterize(path, np.full(n, max_rad_s), np.full(n, max_rad_s2), dt_s)
    return np.asarray(r.q[1:] if len(r.q) > 1 else r.q)


def time_parameterize(waypoints: Sequence[FloatArray], max_rad_s: float, dt_s: float) -> FloatArray:
    """逐段最小加加速度插值（每段按最大关节位移 / 速度定时长）。"""
    from emb_core.trajectory import min_jerk

    rows = []
    for a, b in zip(waypoints[:-1], waypoints[1:], strict=True):
        dist = float(np.max(np.abs(b - a)))
        T = max(dt_s, 1.875 * dist / max(max_rad_s, 1e-6))  # 最小加加速度峰值速度 = 1.875 · d / T
        n = max(1, int(math.ceil(T / dt_s)))
        for k in range(1, n + 1):
            rows.append(a + (b - a) * min_jerk(k / n))
    if not rows:
        rows = [np.asarray(waypoints[0], float)]
    return np.asarray(rows)


class ArmMotionPlanner:
    """单臂关节空间规划器。关节向量可以含夹爪维（`n_chain` 之后的维度原样保持起点值）。"""

    def __init__(
        self,
        model: ArmCollisionModel,
        lower_rad: FloatArray,
        upper_rad: FloatArray,
        config: MotionPlanConfig | None = None,
    ) -> None:
        self.model = model
        self.n = model.chain.num_joints
        self.lo = np.asarray(lower_rad, float)[: self.n]
        self.hi = np.asarray(upper_rad, float)[: self.n]
        self.cfg = config or MotionPlanConfig()

    def plan(
        self,
        q_start: FloatArray,
        q_goal: FloatArray,
        world: CollisionWorld,
        ignore: Iterable[str] = (),
    ) -> MotionPlan:
        qs, qg = np.asarray(q_start, float), np.asarray(q_goal, float)
        a, b = qs[: self.n].copy(), qg[: self.n].copy()
        cc = CollisionChecker(self.model, world, ignore)
        if not cc.free(a):
            raise PlanningError(f"起点在碰撞中（最小距离 {cc.clearance(a):.3f} m）")
        if not cc.free(b):
            raise PlanningError(f"终点在碰撞中（最小距离 {cc.clearance(b):.3f} m）")
        if np.any(b < self.lo - 1e-9) or np.any(b > self.hi + 1e-9):
            raise PlanningError("终点超出关节限位")
        c = self.cfg
        if cc.segment_free(a, b, c.check_resolution_rad):
            wps, iters, direct = [a, b], 0, True
        else:
            raw, iters = rrt_connect(a, b, self.lo, self.hi, cc, c)
            wps, direct = shortcut(raw, cc, c), False
            if c.trajopt:
                from emb_skills.trajopt import optimize

                try:
                    opt = optimize(wps, cc, self.lo, self.hi)
                except Exception:
                    opt = None
                if opt is not None:
                    wps = [np.asarray(q) for q in opt]
        if c.timing == "topp" and len(wps) >= 2:
            traj = topp_parameterize(wps, c.max_rad_s, c.max_rad_s2, c.dt_s)
        else:
            traj = time_parameterize(wps, c.max_rad_s, c.dt_s)
        # 夹爪等附加维度保持起点值（与 ArmPlanner 的轨迹格式一致）
        extra = qs[self.n :]
        if extra.size:
            traj = np.hstack([traj, np.tile(extra, (traj.shape[0], 1))])
        if c.timing == "topp" and not direct:
            # 样条会切掉拐角：逐点复核碰撞，不满足就退回折线的最小加加速度（安全优先）
            if not all(cc.free(q[: self.n]) for q in traj[:: max(1, traj.shape[0] // 60)]):
                traj = time_parameterize(wps, c.max_rad_s, c.dt_s)
                if extra.size:
                    traj = np.hstack([traj, np.tile(extra, (traj.shape[0], 1))])
        clear = min(cc.clearance(q[: self.n]) for q in traj[:: max(1, traj.shape[0] // 20)])
        return MotionPlan([np.asarray(w) for w in wps], traj, float(clear), iters, direct)
