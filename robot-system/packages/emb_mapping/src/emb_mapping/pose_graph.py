"""SE(2) 位姿图优化（SLAM 方案 S5）：高斯-牛顿 / LM + 鲁棒核（Huber / Cauchy），稀疏正规方程。

    g = PoseGraph()
    g.add_node(0, Pose2D(0, 0, 0), fixed=True)
    g.add_node(1, Pose2D(1.0, 0, 0))
    g.add_edge(0, 1, Pose2D(1.0, 0, 0), info=np.diag([100, 100, 400]))       # 里程计 / ICP
    g.add_edge(9, 0, Pose2D(...), info=..., kind="loop")                       # 回环
    report = g.optimize()

- 误差 e = log( z⁻¹ · (xi⁻¹ · xj) )（平面：平移旋到 z 系 + 角度差归一化）；解析雅可比；
- 鲁棒核只作用于回环边（里程计边一般可信）：错误回环被降权而不是把整张图拉歪；
- 求解：正规方程 H Δ = −b，H 为块稀疏；节点 ≤ 几千时稠密 Cholesky 足够；更大时用 `scipy.sparse`（可选）；
- `outliers(threshold)`：优化后卡方检验不通过的回环边（交给回环模块剔除后再优化）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from emb_core.types import Pose2D


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class Edge:
    i: int
    j: int
    z: Pose2D
    info: np.ndarray
    kind: str = "odom"  # odom / loop / prior
    active: bool = True


@dataclass
class OptimizeReport:
    iterations: int
    initial_chi2: float
    final_chi2: float
    converged: bool


@dataclass
class PoseGraph:
    nodes: dict[int, np.ndarray] = field(default_factory=dict)
    fixed: set[int] = field(default_factory=set)
    edges: list[Edge] = field(default_factory=list)
    robust: str = "cauchy"  # none / huber / cauchy（作用于 loop 边）
    robust_delta: float = 1.0

    def add_node(self, nid: int, pose: Pose2D, fixed: bool = False) -> None:
        self.nodes[int(nid)] = np.array([pose.x_m, pose.y_m, pose.yaw_rad], float)
        if fixed:
            self.fixed.add(int(nid))

    def add_edge(
        self,
        i: int,
        j: int,
        z: Pose2D,
        info: np.ndarray | Sequence[float] | None = None,
        kind: str = "odom",
    ) -> Edge:
        if i not in self.nodes or j not in self.nodes:
            raise KeyError(f"边 {i}→{j} 的节点不存在")
        I = np.diag([100.0, 100.0, 400.0]) if info is None else np.asarray(info, float)
        if I.shape == (3,):
            I = np.diag(I)
        e = Edge(int(i), int(j), z, I, kind)
        self.edges.append(e)
        return e

    def pose(self, nid: int) -> Pose2D:
        x = self.nodes[nid]
        return Pose2D(float(x[0]), float(x[1]), float(x[2]))

    # ---------------------------------------------------------------- 误差 / 雅可比

    @staticmethod
    def _error(
        xi: np.ndarray, xj: np.ndarray, z: Pose2D
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ci, si = math.cos(xi[2]), math.sin(xi[2])
        Ri_t = np.array([[ci, si], [-si, ci]])
        dt = xj[:2] - xi[:2]
        cz, sz = math.cos(z.yaw_rad), math.sin(z.yaw_rad)
        Rz_t = np.array([[cz, sz], [-sz, cz]])
        t_ij = Ri_t @ dt
        e = np.zeros(3)
        e[:2] = Rz_t @ (t_ij - np.array([z.x_m, z.y_m]))
        e[2] = _wrap(xj[2] - xi[2] - z.yaw_rad)
        dRi_t = np.array([[-si, ci], [-ci, -si]])
        A = np.zeros((3, 3))
        B = np.zeros((3, 3))
        A[:2, :2] = -Rz_t @ Ri_t
        A[:2, 2] = Rz_t @ (dRi_t @ dt)
        A[2, 2] = -1.0
        B[:2, :2] = Rz_t @ Ri_t
        B[2, 2] = 1.0
        return e, A, B

    def _weight(self, e: Edge, chi2: float) -> float:
        if e.kind != "loop" or self.robust == "none":
            return 1.0
        d2 = self.robust_delta**2
        if self.robust == "huber":
            r = math.sqrt(chi2)
            return 1.0 if r <= self.robust_delta else self.robust_delta / r
        return 1.0 / (1.0 + chi2 / d2)  # cauchy

    def chi2(self) -> float:
        tot = 0.0
        for e in self.edges:
            if e.active:
                r, _, _ = self._error(self.nodes[e.i], self.nodes[e.j], e.z)
                tot += float(r @ e.info @ r)
        return tot

    def _rho(self, e: Edge, chi2: float) -> float:
        """鲁棒代价 ρ(χ²)（与 `_weight` 对应：w = ρ'(χ²)）。LM 的接受 / 回退必须比较它，而不是原始 χ²：
        原始 χ² 被错误回环主导，任何把图拉离错误回环的步都会"变差"而被拒绝，优化卡死。"""
        if e.kind != "loop" or self.robust == "none":
            return chi2
        d2 = self.robust_delta**2
        if self.robust == "huber":
            r = math.sqrt(chi2)
            d = self.robust_delta
            return chi2 if r <= d else 2 * d * r - d2
        return d2 * math.log1p(chi2 / d2)  # cauchy

    def robust_cost(self) -> float:
        tot = 0.0
        for e in self.edges:
            if e.active:
                r, _, _ = self._error(self.nodes[e.i], self.nodes[e.j], e.z)
                tot += self._rho(e, float(r @ e.info @ r))
        return tot

    def edge_chi2(self, e: Edge) -> float:
        r, _, _ = self._error(self.nodes[e.i], self.nodes[e.j], e.z)
        return float(r @ e.info @ r)

    # ---------------------------------------------------------------- 优化

    def optimize(
        self, iterations: int = 20, eps: float = 1e-6, lm_lambda: float = 1e-4
    ) -> OptimizeReport:
        ids = [n for n in sorted(self.nodes) if n not in self.fixed]
        if not ids:
            c = self.chi2()
            return OptimizeReport(0, c, c, True)
        if not self.fixed:
            self.fixed.add(min(self.nodes))  # 规范自由度：固定第一个节点
            ids = [n for n in ids if n not in self.fixed]
        col = {n: k for k, n in enumerate(ids)}
        dim = 3 * len(ids)
        chi0 = self.chi2()
        prev = self.robust_cost()
        lam = lm_lambda
        converged = False
        it = 0
        for it in range(1, iterations + 1):  # noqa: B007  循环后读取 it 作为迭代次数
            H = np.zeros((dim, dim))
            b = np.zeros(dim)
            for e in self.edges:
                if not e.active:
                    continue
                r, A, B = self._error(self.nodes[e.i], self.nodes[e.j], e.z)
                w = self._weight(e, float(r @ e.info @ r))
                Om = e.info * w
                for n1, J1 in ((e.i, A), (e.j, B)):
                    if n1 not in col:
                        continue
                    a = 3 * col[n1]
                    b[a : a + 3] += J1.T @ Om @ r
                    for n2, J2 in ((e.i, A), (e.j, B)):
                        if n2 in col:
                            c2 = 3 * col[n2]
                            H[a : a + 3, c2 : c2 + 3] += J1.T @ Om @ J2
            H += lam * np.diag(np.diag(H) + 1e-9)
            try:
                dx = -np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break
            backup = {n: self.nodes[n].copy() for n in ids}
            for n, k in col.items():
                self.nodes[n] = self.nodes[n] + dx[3 * k : 3 * k + 3]
                self.nodes[n][2] = _wrap(self.nodes[n][2])
            cur = self.robust_cost()
            if cur > prev * (1 + 1e-9):  # 变差：回退并加大阻尼（LM）
                for n in ids:
                    self.nodes[n] = backup[n]
                lam *= 10
                if lam > 1e8:  # 阻尼已经极大仍无法下降：停止，报告未收敛（不能冒充收敛）
                    break
                continue
            lam = max(lam / 10, 1e-9)
            if abs(prev - cur) < eps * max(prev, 1.0) or float(np.abs(dx).max()) < 1e-7:
                prev = cur
                converged = True
                break
            prev = cur
        return OptimizeReport(it, chi0, self.chi2(), converged)

    def outliers(self, threshold: float = 7.81) -> list[Edge]:
        """卡方检验（3 自由度 95% = 7.81）不通过的回环边。"""
        return [
            e for e in self.edges if e.active and e.kind == "loop" and self.edge_chi2(e) > threshold
        ]
