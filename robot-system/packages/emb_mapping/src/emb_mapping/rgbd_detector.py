"""基于像素的 RGB-D 物体检测（ADR-0021）：只用相机彩色图 + 深度图 + 内参，不用任何仿真真值。

流程（经典但可落地的"支撑面 + 聚类 + 外观"方案，真机上同样适用，常作为学习型检测器的兜底和数据标注工具）：

1. 深度反投影得到相机系点云，变换到世界系（相机位姿来自定位 × 外参）；
2. **支撑面去除**：高度直方图找水平面（桌面、台面、地面），保留支撑面上方 `min_height_m`~`max_height_m` 的点；
3. **连通域分割**：候选像素在图像上做连通域（8 邻域），再按 3D 尺寸过滤（太大是家具，太小是噪声）；
4. **外观分类**：每个候选区域的 HSV 颜色直方图 + 3D 尺寸 + 形状特征，与类别原型（`ObjectCatalog`）做最近邻，
   距离换算成分数；低于阈值的判为未知物体（label = "unknown"），不参与操作但进地图用于避障与报告。

输出与学习型检测器相同的 `Detection(label, score, box, mask)`；以后换成 YOLO-seg 等，只替换本组件。
原型可以从少量带标签的观测中学习（`ObjectCatalog.fit`），真机上几张照片即可完成新物体注册。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emb_core.errors import ValidationError
from emb_core.geometry import Transform
from emb_core.interfaces import Detection
from emb_core.types import CameraFrame, CameraIntrinsics, FloatArray

H_BINS, S_BINS = 12, 4


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB (..., 3) → HSV，H ∈ [0, 1)，S、V ∈ [0, 1]。纯 numpy。"""
    x = rgb.astype(np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = np.max(x, axis=-1)
    mn = np.min(x, axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-9
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = ((g[rm] - b[rm]) / d[rm]) % 6.0
    h[gm] = (b[gm] - r[gm]) / d[gm] + 2.0
    h[bm] = (r[bm] - g[bm]) / d[bm] + 4.0
    h = h / 6.0
    s = np.where(mx > 1e-9, d / np.maximum(mx, 1e-9), 0.0)
    return np.stack([h, s, mx], axis=-1)


def color_histogram(hsv: np.ndarray) -> np.ndarray:
    """H×S 联合直方图（低饱和度像素单独一格"灰"，避免色相噪声），L1 归一化。"""
    hsv = hsv.reshape(-1, 3)
    gray = hsv[:, 1] < 0.15
    hist = np.zeros(H_BINS * S_BINS + 1)
    if (~gray).any():
        hi = np.minimum((hsv[~gray, 0] * H_BINS).astype(int), H_BINS - 1)
        si = np.minimum(((hsv[~gray, 1] - 0.15) / 0.85 * S_BINS).astype(int), S_BINS - 1)
        np.add.at(hist, hi * S_BINS + si, 1.0)
    hist[-1] = float(gray.sum())
    return hist / max(hist.sum(), 1.0)


@dataclass(frozen=True)
class Features:
    hist: np.ndarray  # 颜色直方图
    size_m: np.ndarray  # 3D 包围盒尺寸（排序后，大到小），对朝向不敏感
    height_m: float  # 离支撑面的高度
    fill: float  # 掩码像素 / 包围框像素（圆 vs 方、开口容器）


@dataclass
class Prototype:
    label: str
    hist: np.ndarray
    size_m: np.ndarray
    height_m: float
    fill: float
    n: int = 1


@dataclass
class ObjectCatalog:
    """类别原型库。距离 = 颜色直方图 Bhattacharyya 距离 + 尺寸相对误差 + 填充率差（加权）。"""

    prototypes: list[Prototype] = field(default_factory=list)
    w_color: float = 1.0
    w_size: float = 1.5
    w_fill: float = 0.5
    max_distance: float = 0.8

    @staticmethod
    def distance_terms(f: Features, p: Prototype) -> tuple[float, float, float]:
        bc = float(np.sum(np.sqrt(f.hist * p.hist)))
        d_color = math.sqrt(max(0.0, 1.0 - bc))
        d_size = float(np.mean(np.abs(f.size_m - p.size_m) / np.maximum(p.size_m, 0.01)))
        d_fill = abs(f.fill - p.fill)
        return d_color, d_size, d_fill

    def distance(self, f: Features, p: Prototype) -> float:
        c, s, fi = self.distance_terms(f, p)
        return self.w_color * c + self.w_size * min(s, 2.0) + self.w_fill * fi

    def classify(self, f: Features) -> tuple[str, float]:
        """返回（类别，分数 ∈ [0, 1]）；最近原型距离超过阈值时为 ("unknown", 分数)。"""
        if not self.prototypes:
            return "unknown", 0.0
        dists = sorted((self.distance(f, p), p.label) for p in self.prototypes)
        d0, label = dists[0]
        # 与第二近的不同类别拉开的程度也计入分数（歧义时降分）
        d1 = next((d for d, lab in dists[1:] if lab != label), self.max_distance * 2)
        margin = max(0.0, min(1.0, (d1 - d0) / max(self.max_distance, 1e-6)))
        score = max(0.0, 1.0 - d0 / self.max_distance) * (0.5 + 0.5 * margin)
        if d0 > self.max_distance:
            return "unknown", score
        return label, float(min(1.0, score))

    def fit(self, samples: Iterable[tuple[str, Features]]) -> None:
        """由带标签的样本学原型（每类取均值；真机上的"新物体注册"就是这一步）。"""
        groups: dict[str, list[Features]] = {}
        for label, f in samples:
            groups.setdefault(label, []).append(f)
        self.prototypes = [
            Prototype(
                label,
                np.mean([f.hist for f in fs], axis=0),
                np.mean([f.size_m for f in fs], axis=0),
                float(np.mean([f.height_m for f in fs])),
                float(np.mean([f.fill for f in fs])),
                len(fs),
            )
            for label, fs in groups.items()
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": {"color": self.w_color, "size": self.w_size, "fill": self.w_fill},
            "max_distance": self.max_distance,
            "prototypes": [
                {
                    "label": p.label,
                    "hist": [round(float(v), 5) for v in p.hist],
                    "size_m": [round(float(v), 4) for v in p.size_m],
                    "height_m": round(p.height_m, 4),
                    "fill": round(p.fill, 4),
                    "n": p.n,
                }
                for p in self.prototypes
            ],
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> ObjectCatalog:
        w = dict(d.get("weights", {}))
        cat = ObjectCatalog(
            w_color=float(w.get("color", 1.0)),
            w_size=float(w.get("size", 1.5)),
            w_fill=float(w.get("fill", 0.5)),
            max_distance=float(d.get("max_distance", 0.8)),
        )
        for p in d.get("prototypes", []):
            cat.prototypes.append(
                Prototype(
                    str(p["label"]),
                    np.asarray(p["hist"], float),
                    np.asarray(p["size_m"], float),
                    float(p["height_m"]),
                    float(p["fill"]),
                    int(p.get("n", 1)),
                )
            )
        return cat


@dataclass(frozen=True)
class DetectorConfig:
    min_height_m: float = 0.006  # 支撑面上方多少算物体（去掉桌面噪声）
    max_height_m: float = 0.25
    min_size_m: float = 0.015
    max_size_m: float = 0.20
    min_pixels: int = 10
    max_range_m: float = 2.5
    plane_bin_m: float = 0.01
    min_plane_fraction: float = (
        0.08  # 支撑面至少占有效深度点的比例（墙、柜门等竖直面在高度上是分散的，不会成峰）
    )
    plane_normal_min_z: float = 0.9  # 支撑面像素的法向 z 分量下限（只把水平面当作支撑面）
    depth_edge_m: float = 0.03  # 相邻像素深度差大于该值视为不同物体（断开连通域）


class RgbdObjectDetector:
    """实现 `Detector` 接口；`detect(frame)` 需要 `frame.depth_m`、`frame.intrinsics`，
    相机位姿由 `camera_pose()` 提供（世界系、光学坐标系约定）。"""

    def __init__(
        self, catalog: ObjectCatalog, camera_pose: Any, config: DetectorConfig | None = None
    ) -> None:
        self.catalog = catalog
        self.camera_pose = camera_pose
        self.config = config or DetectorConfig()
        self.last_candidates: list[
            tuple[Features, np.ndarray, tuple[float, float, float, float]]
        ] = []

    # ---------------------------------------------------------------- 几何

    def _points_world(self, frame: CameraFrame, T: Transform) -> tuple[np.ndarray, np.ndarray]:
        K = frame.intrinsics
        depth = np.asarray(frame.depth_m, dtype=np.float64)
        h, w = depth.shape
        us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        valid = np.isfinite(depth) & (depth > 0.05) & (depth < self.config.max_range_m)
        z = np.where(valid, depth, 0.0)
        pc = np.stack([(us - K.cx) / K.fx * z, (vs - K.cy) / K.fy * z, z], axis=-1)
        pw = pc @ np.asarray(T.rotation).T + np.asarray(T.translation_m)
        return pw, valid

    @staticmethod
    def normals_z(pw: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """由相邻像素的世界坐标差分估计法向，返回 |n_z|（1 = 水平面）。无效处为 0。"""
        dx = np.zeros_like(pw)
        dy = np.zeros_like(pw)
        dx[:, 1:-1] = pw[:, 2:] - pw[:, :-2]
        dy[1:-1, :] = pw[2:, :] - pw[:-2, :]
        n = np.cross(dx, dy)
        norm = np.linalg.norm(n, axis=-1)
        nz = np.where(norm > 1e-12, np.abs(n[..., 2]) / np.maximum(norm, 1e-12), 0.0)
        ok = valid.copy()
        ok[:, 0] = ok[:, -1] = False
        ok[0, :] = ok[-1, :] = False
        ok[:, 1:-1] &= valid[:, 2:] & valid[:, :-2]
        ok[1:-1, :] &= valid[2:, :] & valid[:-2, :]
        return np.where(ok, nz, 0.0)

    def support_heights(self, zs: np.ndarray, weight_total: int | None = None) -> list[float]:
        """水平像素高度直方图的峰：支撑面（桌面、台面、地面）的高度。

        `zs` 应只包含法向接近竖直的像素（水平面）；峰的高度占全部有效点的比例不低于 `min_plane_fraction`。
        相邻峰合并（同一平面的量化误差）。
        """
        c = self.config
        if zs.size == 0:
            return []
        total = weight_total if weight_total is not None else zs.size
        lo, hi = float(zs.min()), float(zs.max())
        bins = np.arange(lo, hi + 2 * c.plane_bin_m, c.plane_bin_m)
        hist, edges = np.histogram(zs, bins=bins)
        peaks: list[float] = []
        for i in range(hist.size):
            if hist[i] < c.min_plane_fraction * total:
                continue
            left = hist[i - 1] if i > 0 else -1
            right = hist[i + 1] if i + 1 < hist.size else -1
            if hist[i] >= left and hist[i] >= right:
                sel = zs[(zs >= edges[i]) & (zs < edges[i + 1])]
                z = float(np.median(sel))
                if not peaks or z - peaks[-1] > 2 * c.plane_bin_m:
                    peaks.append(z)
        return peaks

    # ---------------------------------------------------------------- 检测

    def features_of(
        self, frame: CameraFrame, pw: np.ndarray, mask: np.ndarray, support_z: float
    ) -> Features:
        hsv = rgb_to_hsv(np.asarray(frame.color)[mask])
        pts = pw[mask]
        lo = np.percentile(pts, 5, axis=0)
        hi = np.percentile(pts, 95, axis=0)
        ext = hi - lo
        # [水平长边, 水平短边, 高]：水平尺寸按大小排序（对朝向不敏感），高度从支撑面算起（看不到底部）
        horiz = sorted([float(ext[0]), float(ext[1])], reverse=True)
        size = np.array([horiz[0], horiz[1], float(hi[2] - support_z)])
        ys, xs = np.nonzero(mask)
        box_px = max(1, (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
        return Features(
            color_histogram(hsv), size, float(hi[2] - support_z), float(mask.sum() / box_px)
        )

    def candidates(
        self, frame: CameraFrame
    ) -> list[tuple[Features, np.ndarray, tuple[float, float, float, float]]]:
        if frame.depth_m is None or frame.intrinsics is None:
            raise ValidationError("RGB-D 检测需要深度图和内参")
        from scipy import ndimage

        c = self.config
        T = self.camera_pose()
        pw, valid = self._points_world(frame, T)
        horiz = self.normals_z(pw, valid) > c.plane_normal_min_z
        planes = self.support_heights(pw[..., 2][horiz], int(valid.sum()))
        if not planes:
            return []
        z = pw[..., 2]
        # 每个像素的支撑面：低于该点的最高平面
        plane_arr = np.asarray(sorted(planes))
        idx = np.searchsorted(plane_arr, z - c.min_height_m, side="right") - 1
        support = np.where(idx >= 0, plane_arr[np.clip(idx, 0, None)], -np.inf)
        above = z - support
        cand = valid & (idx >= 0) & (above > c.min_height_m) & (above < c.max_height_m)
        # 深度不连续处断开，避免相邻物体 / 物体与背景粘连
        depth = np.asarray(frame.depth_m, dtype=np.float64)
        gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1]))
        gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
        cand &= (gx < c.depth_edge_m) & (gy < c.depth_edge_m)
        labels, n = ndimage.label(cand, structure=np.ones((3, 3)))
        out = []
        for k in range(1, n + 1):
            m = labels == k
            if m.sum() < c.min_pixels:
                continue
            # 每个连通域用它自己的支撑面（区域内最常见的）
            sup = float(np.median(support[m]))
            f = self.features_of(frame, pw, m, sup)
            if max(f.size_m) < c.min_size_m or f.size_m[0] > c.max_size_m:
                continue
            ys, xs = np.nonzero(m)
            box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            out.append((f, m, box))
        return out

    def detect(self, frame: CameraFrame) -> list[Detection]:
        cands = self.candidates(frame)
        self.last_candidates = cands
        dets = []
        for f, m, box in cands:
            label, score = self.catalog.classify(f)
            dets.append(Detection(label, score, box, mask=m))
        return dets


def color_bins(rgb: np.ndarray) -> np.ndarray:
    """逐像素的直方图格号（与 `color_histogram` 同一分格；灰色像素为最后一格）。"""
    hsv = rgb_to_hsv(np.asarray(rgb).reshape(-1, 3))
    out = np.full(len(hsv), H_BINS * S_BINS, dtype=np.int64)
    col = hsv[:, 1] >= 0.15
    hi = np.minimum((hsv[col, 0] * H_BINS).astype(int), H_BINS - 1)
    si = np.minimum(((hsv[col, 1] - 0.15) / 0.85 * S_BINS).astype(int), S_BINS - 1)
    out[col] = hi * S_BINS + si
    return out


def content_points(
    frame: CameraFrame,
    mask: np.ndarray,
    inner: Prototype,
    outer: Prototype,
    T_world_cam: Transform,
    ratio: float = 3.0,
) -> np.ndarray | None:
    """容器掩码里"像被放进去的物体"的像素，投到世界系（N × 3）（ADR-0030 放置确认）。

    物体放进容器后，像素检测常把两者分成**一个**连通域（深度连续、都在支撑面上方），只认出容器、看不到物体；
    物体贴着容器外沿时也会并进同一个连通域。所以不能只数像素，要看这些像素**在哪里**：
    取物体原型直方图里明显多于容器原型的格（物体占比 ≥ 0.05 且 ≥ ratio × 容器占比），把掩码里落在这些格、
    深度有效的像素反投影到世界系，调用方拿它们的中心和容器位置比较。两者颜色相近（没有区分格）时返回 None。
    """
    distinct = (inner.hist >= 0.05) & (inner.hist >= ratio * outer.hist)
    K = frame.intrinsics
    if not distinct.any() or frame.depth_m is None or K is None:
        return None
    m = np.asarray(mask, bool)
    vs, us = np.nonzero(m)
    bins = color_bins(np.asarray(frame.color)[vs, us])
    keep = distinct[bins]
    z = np.asarray(frame.depth_m, dtype=np.float64)[vs[keep], us[keep]]
    ok = np.isfinite(z) & (z > 0.05)
    u, v, z = us[keep][ok] + 0.5, vs[keep][ok] + 0.5, z[ok]
    pc = np.stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z], axis=-1)
    return np.asarray(
        pc @ np.asarray(T_world_cam.rotation).T + np.asarray(T_world_cam.translation_m)
    )


def downsample_frame(frame: CameraFrame, max_width_px: int) -> CameraFrame:
    """按整数步长降采样到宽度 ≤ max_width_px（ADR-0030），内参同步缩放。

    真机头部相机 640×480 时像素检测约 160 ~ 290 ms（开发机），仿真用 160×120。检测前降到 320×240：
    检测、掩码投影都用降采样后的帧和内参，像素坐标与内参一致。步长取样（不插值）保证深度值不被跨边缘混合。
    """
    w = frame.color.shape[1]
    k = max(1, -(-w // int(max_width_px)))  # 向上取整
    if k == 1:
        return frame
    K = frame.intrinsics
    intr = None
    if K is not None:
        intr = CameraIntrinsics(
            -(-K.width // k),
            -(-K.height // k),
            K.fx / k,
            K.fy / k,
            K.cx / k,
            K.cy / k,
            K.distortion,
        )
    depth = None if frame.depth_m is None else frame.depth_m[::k, ::k]
    return CameraFrame(frame.color[::k, ::k], frame.stamp_s, frame.frame_id, depth, intr)


def learn_catalog(
    samples: Sequence[tuple[str, Features]], max_distance: float = 0.8
) -> ObjectCatalog:
    cat = ObjectCatalog(max_distance=max_distance)
    cat.fit(samples)
    return cat


def features_distance_matrix(cat: ObjectCatalog, feats: Sequence[Features]) -> FloatArray:
    return np.array([[cat.distance(f, p) for p in cat.prototypes] for f in feats])
