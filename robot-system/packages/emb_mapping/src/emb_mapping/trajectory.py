"""轨迹评测：TUM 格式、时间戳关联、Umeyama 对齐、ATE / RPE（ADR-0014）。

TUM 格式每行：`timestamp tx ty tz qx qy qz qw`（`#` 开头为注释）。

指标定义与 evo 一致：
- ATE（APE 平移部分）：对齐后 ||t_gt_i - t_est_i|| 的 RMSE / 均值 / 中位数 / 最大值。
- RPE：固定帧间隔 Δ，E_i = (Q_i^-1 Q_{i+Δ})^-1 (P_i^-1 P_{i+Δ})，统计平移范数与旋转角。
  RPE 与全局对齐无关（相对运动不受全局刚体变换影响；Sim(3) 时需要先乘尺度）。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emb_core.errors import ConfigError, ValidationError
from emb_core.geometry import Transform, matrix_to_quat, quat_to_matrix, rotation_angle_rad
from emb_core.types import FloatArray


@dataclass(frozen=True)
class Trajectory:
    """位姿序列。`poses` 为 (N, 4, 4) 的 T_world_body。"""

    stamps_s: FloatArray
    poses: FloatArray

    def __post_init__(self) -> None:
        t = np.asarray(self.stamps_s, dtype=np.float64).reshape(-1)
        p = np.asarray(self.poses, dtype=np.float64)
        if p.ndim != 3 or p.shape[1:] != (4, 4) or p.shape[0] != t.shape[0]:
            raise ValidationError(f"poses 形状应为 ({t.shape[0]}, 4, 4)，实际 {p.shape}")
        if t.size > 1 and np.any(np.diff(t) <= 0):
            raise ValidationError("轨迹时间戳必须严格递增")
        object.__setattr__(self, "stamps_s", t)
        object.__setattr__(self, "poses", p)

    def __len__(self) -> int:
        return int(self.stamps_s.shape[0])

    @property
    def positions_m(self) -> FloatArray:
        return np.asarray(self.poses[:, :3, 3])

    def path_length_m(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(np.sum(np.linalg.norm(np.diff(self.positions_m, axis=0), axis=1)))

    def transformed(self, T: FloatArray, scale: float = 1.0) -> Trajectory:
        """左乘变换：P' = T · diag(s) · P（尺度只作用于平移）。"""
        out = self.poses.copy()
        out[:, :3, 3] *= scale
        out = np.einsum("ij,njk->nik", T, out)
        return Trajectory(self.stamps_s, out)

    def subset(self, idx: Sequence[int] | FloatArray) -> Trajectory:
        i = np.asarray(idx, dtype=np.int64)
        return Trajectory(self.stamps_s[i], self.poses[i])


def read_tum(path: str | Path) -> Trajectory:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"轨迹文件不存在：{p}")
    rows: list[list[float]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.replace(",", " ").split()
        if len(parts) != 8:
            raise ValidationError(
                f"{p}:{lineno} 应有 8 列（t tx ty tz qx qy qz qw），实际 {len(parts)}"
            )
        try:
            rows.append([float(v) for v in parts])
        except ValueError as exc:
            raise ValidationError(f"{p}:{lineno} 含非数字：{exc}") from exc
    if not rows:
        raise ValidationError(f"轨迹文件为空：{p}")
    arr = np.asarray(rows)
    order = np.argsort(arr[:, 0], kind="stable")
    arr = arr[order]
    keep = np.concatenate([[True], np.diff(arr[:, 0]) > 0])  # 去掉重复时间戳
    arr = arr[keep]
    poses = np.repeat(np.eye(4)[None], arr.shape[0], axis=0)
    for i, row in enumerate(arr):
        poses[i, :3, :3] = quat_to_matrix(row[4:8])
        poses[i, :3, 3] = row[1:4]
    return Trajectory(arr[:, 0], poses)


def write_tum(path: str | Path, traj: Trajectory) -> None:
    lines = ["# timestamp tx ty tz qx qy qz qw"]
    for t, pose in zip(traj.stamps_s, traj.poses, strict=True):
        q = matrix_to_quat(pose[:3, :3])
        x, y, z = pose[:3, 3]
        lines.append(f"{t:.9f} {x:.9f} {y:.9f} {z:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def associate(
    a: Trajectory, b: Trajectory, max_diff_s: float = 0.02, offset_s: float = 0.0
) -> tuple[Trajectory, Trajectory]:
    """按时间戳最近邻关联（一对一，贪心按时间差从小到大），返回配对后的两条轨迹。"""
    if len(a) == 0 or len(b) == 0:
        raise ValidationError("轨迹为空，无法关联")
    tb = b.stamps_s + offset_s
    idx = np.searchsorted(tb, a.stamps_s)
    cand: list[tuple[float, int, int]] = []
    for i, j in enumerate(idx):
        for k in (j - 1, j):
            if 0 <= k < len(b):
                d = abs(a.stamps_s[i] - tb[k])
                if d <= max_diff_s:
                    cand.append((d, i, int(k)))
    cand.sort()
    used_a: set[int] = set()
    used_b: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, i, k in cand:
        if i not in used_a and k not in used_b:
            used_a.add(i)
            used_b.add(k)
            pairs.append((i, k))
    if len(pairs) < 3:
        raise ValidationError(
            f"时间戳关联后只有 {len(pairs)} 对（max_diff_s={max_diff_s}），请检查时间偏移"
        )
    pairs.sort()
    ia = [p[0] for p in pairs]
    ib = [p[1] for p in pairs]
    return a.subset(ia), b.subset(ib)


def umeyama(src: FloatArray, dst: FloatArray, with_scale: bool = False) -> tuple[FloatArray, float]:
    """求 dst ≈ s·R·src + t 的最小二乘解（Umeyama 1991）。返回 (4x4 [R|t], s)。"""
    x = np.asarray(src, dtype=np.float64)
    y = np.asarray(dst, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or x.shape[0] < 3:
        raise ValidationError(f"umeyama 需要形状相同的 (N>=3, 3) 点集，实际 {x.shape} / {y.shape}")
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    n = x.shape[0]
    cov = yc.T @ xc / n
    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[2, 2] = -1.0
    rot = u @ s_mat @ vt
    var_x = float(np.sum(xc**2) / n)
    scale = float(np.trace(np.diag(d) @ s_mat) / var_x) if with_scale and var_x > 0 else 1.0
    t = my - scale * rot @ mx
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = t
    return T, scale


@dataclass(frozen=True)
class ErrorStats:
    rmse: float
    mean: float
    median: float
    std: float
    min: float
    max: float
    count: int

    @staticmethod
    def of(values: FloatArray) -> ErrorStats:
        v = np.asarray(values, dtype=np.float64)
        if v.size == 0:
            nan = float("nan")
            return ErrorStats(nan, nan, nan, nan, nan, nan, 0)
        return ErrorStats(
            rmse=float(np.sqrt(np.mean(v**2))),
            mean=float(v.mean()),
            median=float(np.median(v)),
            std=float(v.std()),
            min=float(v.min()),
            max=float(v.max()),
            count=int(v.size),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "rmse": self.rmse,
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "count": float(self.count),
        }


def align(
    gt: Trajectory, est: Trajectory, mode: str = "se3"
) -> tuple[Trajectory, FloatArray, float]:
    """把 est 对齐到 gt。mode: none / se3 / sim3 / origin（首帧对齐）。"""
    if len(gt) != len(est):
        raise ValidationError("对齐前需要先关联，使两条轨迹长度一致")
    if mode == "none":
        return est, np.eye(4), 1.0
    if mode == "origin":
        T = gt.poses[0] @ np.linalg.inv(est.poses[0])
        return est.transformed(T), T, 1.0
    if mode not in ("se3", "sim3"):
        raise ConfigError(f"对齐方式应为 none / origin / se3 / sim3：{mode}")
    T, s = umeyama(est.positions_m, gt.positions_m, with_scale=(mode == "sim3"))
    return est.transformed(T, s), T, s


def ate(gt: Trajectory, est: Trajectory, align_mode: str = "se3") -> tuple[ErrorStats, float]:
    """绝对轨迹误差（平移，米）。输入需已关联。返回 (统计, 对齐尺度)。"""
    aligned, _, s = align(gt, est, align_mode)
    err = np.linalg.norm(gt.positions_m - aligned.positions_m, axis=1)
    return ErrorStats.of(err), s


def rpe(
    gt: Trajectory, est: Trajectory, delta: int = 1, scale: float = 1.0
) -> tuple[ErrorStats, ErrorStats]:
    """相对位姿误差（按帧间隔 delta）。返回 (平移误差 m, 旋转误差 deg)。输入需已关联。"""
    if len(gt) != len(est):
        raise ValidationError("RPE 需要先关联两条轨迹")
    if delta < 1 or delta >= len(gt):
        raise ValidationError(f"delta 应在 [1, {len(gt) - 1}]：{delta}")
    trans, rot = [], []
    est_poses = est.poses.copy()
    est_poses[:, :3, 3] *= scale
    for i in range(len(gt) - delta):
        q_rel = np.linalg.inv(gt.poses[i]) @ gt.poses[i + delta]
        p_rel = np.linalg.inv(est_poses[i]) @ est_poses[i + delta]
        e = np.linalg.inv(q_rel) @ p_rel
        trans.append(float(np.linalg.norm(e[:3, 3])))
        rot.append(math.degrees(rotation_angle_rad(e[:3, :3])))
    return ErrorStats.of(np.asarray(trans)), ErrorStats.of(np.asarray(rot))


@dataclass(frozen=True)
class SlamMetrics:
    ate_m: ErrorStats
    rpe_trans_m: ErrorStats
    rpe_rot_deg: ErrorStats
    scale: float
    matched: int
    gt_poses: int
    est_poses: int
    tracking_coverage: float  # 被成功关联的真值帧比例（近似 1 - 跟踪丢失率）
    gt_length_m: float

    def to_dict(self) -> dict[str, object]:
        return {
            "ate_m": self.ate_m.to_dict(),
            "rpe_trans_m": self.rpe_trans_m.to_dict(),
            "rpe_rot_deg": self.rpe_rot_deg.to_dict(),
            "scale": self.scale,
            "matched": self.matched,
            "gt_poses": self.gt_poses,
            "est_poses": self.est_poses,
            "tracking_coverage": self.tracking_coverage,
            "gt_length_m": self.gt_length_m,
        }


def evaluate(
    gt: Trajectory,
    est: Trajectory,
    align_mode: str = "se3",
    max_diff_s: float = 0.02,
    offset_s: float = 0.0,
    rpe_delta: int = 1,
) -> SlamMetrics:
    """完整评测：关联 → 对齐 → ATE / RPE → 跟踪覆盖率。"""
    g, e = associate(gt, est, max_diff_s, offset_s)
    ate_stats, scale = ate(g, e, align_mode)
    delta = min(rpe_delta, len(g) - 1)
    rpe_t, rpe_r = rpe(g, e, delta, scale if align_mode == "sim3" else 1.0)
    return SlamMetrics(
        ate_m=ate_stats,
        rpe_trans_m=rpe_t,
        rpe_rot_deg=rpe_r,
        scale=scale,
        matched=len(g),
        gt_poses=len(gt),
        est_poses=len(est),
        tracking_coverage=len(g) / len(gt),
        gt_length_m=g.path_length_m(),
    )


def trajectory_from_transforms(
    stamps_s: Sequence[float], transforms: Sequence[Transform]
) -> Trajectory:
    return Trajectory(
        np.asarray(stamps_s, dtype=np.float64), np.stack([t.matrix() for t in transforms])
    )
