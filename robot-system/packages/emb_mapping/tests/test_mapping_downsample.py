"""检测前降采样（ADR-0030）：像素坐标 ↔ 内参一致，降采样前后同一像素反投影到同一条视线。"""

from __future__ import annotations

import numpy as np

from emb_core.types import CameraFrame, CameraIntrinsics
from emb_mapping.rgbd_detector import downsample_frame


def _frame(w: int = 640, h: int = 480) -> CameraFrame:
    rng = np.random.default_rng(0)
    return CameraFrame(
        rng.integers(0, 255, (h, w, 3)).astype(np.uint8),
        1.5,
        "head",
        rng.uniform(0.3, 2.0, (h, w)).astype(np.float32),
        CameraIntrinsics(w, h, 615.0, 612.0, 321.3, 238.7, (0.1, -0.05, 0.0, 0.0, 0.0)),
    )


def test_rays_and_depth_are_preserved() -> None:
    f = _frame()
    d = downsample_frame(f, 320)
    assert (
        d.color.shape == (240, 320, 3) and d.depth_m is not None and d.depth_m.shape == (240, 320)
    )
    K, k2 = f.intrinsics, d.intrinsics
    assert K is not None and k2 is not None and (k2.width, k2.height) == (320, 240)
    assert k2.distortion == K.distortion and d.stamp_s == f.stamp_s
    for u2, v2 in ((0, 0), (100, 37), (319, 239)):
        u, v = 2 * u2, 2 * v2
        ray_full = ((u - K.cx) / K.fx, (v - K.cy) / K.fy)
        ray_small = ((u2 - k2.cx) / k2.fx, (v2 - k2.cy) / k2.fy)
        np.testing.assert_allclose(ray_full, ray_small, atol=1e-12)
        assert d.depth_m[v2, u2] == f.depth_m[v, u]  # 步长取样：深度不跨边缘混合


def test_no_op_when_already_small_and_odd_sizes_round_up() -> None:
    f = _frame(160, 120)
    assert downsample_frame(f, 320) is f
    d = downsample_frame(_frame(641, 481), 320)
    assert d.color.shape[:2] == d.depth_m.shape == (161, 214)  # type: ignore[union-attr]
    assert d.intrinsics is not None and (d.intrinsics.width, d.intrinsics.height) == (214, 161)
