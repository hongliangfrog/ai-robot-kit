"""融合定位（差距 G2）：包装 `ScanMatchLocalizer`，同时喂 EKF，得到带不确定性的位姿与"是否丢失"。

不改变原定位器的行为（导航仍用它校正后的位姿，旧测试全部不变）；额外提供：

- `confidence`：EKF 协方差换算的置信度（0 ~ 1）；
- `lost`：连续拒绝激光观测或协方差过大；
- `gyro`：可选 IMU 角速度源（真机接入后，打滑时转角由陀螺仪提供）；
- 指标：`localization_confidence`（仪表）、`localization_lost_total`（计数器）。

EKF 的观测来自原定位器每次成功的扫描匹配（`corrections` 增长即有新观测），预测来自里程计增量。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from emb_core.metrics import REGISTRY
from emb_core.types import Pose2D
from emb_mapping.state_estimator import EstimatorConfig, EstimatorHealth, PlanarEKF

OUTPUT_MODES = ("match", "guarded")


class FusedLocalizer:
    """`output`（迭代 v6）：
    - `match`（默认，旧行为）：`pose2d()` 返回扫描匹配结果，EKF 只做健康监控；
    - `guarded`：本周期匹配结果被 EKF 门限拒绝时返回 EKF 估计（里程计外推），不让跳变的位姿进入导航。
    """

    def __init__(
        self,
        inner: Any,
        odom: Callable[[], Pose2D],
        gyro_dyaw: Callable[[], float | None] | None = None,
        config: EstimatorConfig | None = None,
        output: str = "match",
    ) -> None:
        if output not in OUTPUT_MODES:
            raise ValueError(f"FusedLocalizer.output 只能是 {OUTPUT_MODES}：{output}")
        self.inner = inner
        self._odom = odom
        self._gyro = gyro_dyaw
        self.output = output
        self._last_rejected = False
        self.guarded_count = 0
        self.ekf = PlanarEKF(config or EstimatorConfig())
        # 迭代 v28：跳变防护次数（guarded 输出了 EKF 估计的周期数），机队看板据此发现"某台机器人某个场地总在误匹配"
        self._m_guarded = REGISTRY.counter(
            "localization_guarded_total", "定位跳变防护次数（输出 EKF 估计代替匹配结果）"
        )
        self._last_odom: Pose2D | None = None
        self._n_corr = len(getattr(inner, "corrections", []))
        self._was_lost = False
        self._m_conf = REGISTRY.gauge("localization_confidence", "定位置信度（EKF）")
        self._m_lost = REGISTRY.counter("localization_lost_total", "定位丢失次数")

    # ---------------------------------------------------------------- 与原定位器相同的接口

    def __getattr__(self, item: str) -> Any:
        return getattr(self.inner, item)

    def set_pose(self, p: Pose2D) -> None:
        self.inner.set_pose(p)
        self.ekf.reset(p)
        self._last_odom = self._odom()
        self._was_lost = False
        self._last_rejected = False

    def relocalize(self, candidates: Any = None) -> bool:
        ok = bool(self.inner.relocalize(candidates))
        if ok:
            p = self.inner.predicted()
            self.ekf.reset(p, std_xy=0.03, std_yaw=0.03)
            self._last_odom = self._odom()
            self._was_lost = False
            self._last_rejected = False
        return ok

    def pose2d(self) -> Pose2D:
        p: Pose2D = self.inner.pose2d()
        self._fuse(p)
        if self.output == "guarded" and self._last_rejected:
            self.guarded_count += 1
            self._m_guarded.inc()
            return self.ekf.pose
        return p

    # ---------------------------------------------------------------- 融合

    def _fuse(self, matched: Pose2D) -> None:
        o = self._odom()
        if self._last_odom is None:
            self.ekf.reset(matched)
            self._last_odom = o
            return
        d = self._last_odom.inverse().compose(o)
        self._last_odom = o
        gyro = self._gyro() if self._gyro is not None else None
        if abs(d.x_m) + abs(d.y_m) + abs(d.yaw_rad) > 1e-9 or gyro:
            self.ekf.predict(d.x_m, d.y_m, d.yaw_rad, gyro)
        n = len(getattr(self.inner, "corrections", []))
        if n > self._n_corr:
            self._n_corr = n
            accepted = self.ekf.update_pose(
                matched, float(getattr(self.inner, "last_score", 1.0)) or 0.5
            )
            self._last_rejected = not accepted
        elif self.output == "guarded":
            # 没有新的匹配观测：匹配结果只是里程计外推，与 EKF 一致性按马氏距离判断（跳变发生在两次校正之间也能拦住）
            self._last_rejected = self._inconsistent(matched)

    def _inconsistent(self, p: Pose2D) -> bool:
        import numpy as np

        e = np.array(
            [
                p.x_m - self.ekf.x[0],
                p.y_m - self.ekf.x[1],
                (p.yaw_rad - self.ekf.x[2] + np.pi) % (2 * np.pi) - np.pi,
            ]
        )
        S = (
            self.ekf.P
            + np.diag(
                [
                    self.ekf.config.scan_xy_noise,
                    self.ekf.config.scan_xy_noise,
                    self.ekf.config.scan_yaw_noise,
                ]
            )
            ** 2
        )
        try:
            nis = float(e @ np.linalg.solve(S, e))
        except np.linalg.LinAlgError:
            return False
        return nis > self.ekf.config.gate_chi2
        h = self.ekf.health()
        self._m_conf.set(h.confidence)
        if h.lost and not self._was_lost:
            self._m_lost.inc()
        self._was_lost = h.lost

    @property
    def health(self) -> EstimatorHealth:
        return self.ekf.health()

    @property
    def confidence(self) -> float:
        return self.ekf.health().confidence

    @property
    def lost(self) -> bool:
        return self.ekf.health().lost
