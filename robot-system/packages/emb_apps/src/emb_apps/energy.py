"""能耗估计（产品待办 P17）：做任务前估算够不够电，不够先充电，不要做到一半没电。

模型（在线学习，每台机器 / 每个场所不同）：
    耗电(%) = 待机功耗 × 时长 + 行驶系数 × 路程(m) + 每次操作耗电 × 抓放次数
- 每个任务结束用实际电量差更新三个系数（递推最小二乘，遗忘因子 0.98，系数限定非负）；
- `estimate(path_m, manipulations, duration_s)` → 预计耗电；
- `enough(soc, estimate, reserve)`：做完后电量 ≥ 回充所需（到充电桩的路程耗电）+ 安全余量 `reserve`；
- 持久化 JSON。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class EnergyModel:
    # [待机 %/s, 行驶 %/m, 操作 %/次]；初值按 BOM 的保守估计（8 h 待机、每米 0.05%、每次抓放 0.1%）
    theta: np.ndarray = field(default_factory=lambda: np.array([100.0 / (8 * 3600), 0.05, 0.1]))
    P: np.ndarray = field(default_factory=lambda: np.diag([1e-6, 1e-2, 1e-2]))
    forget: float = 0.98
    samples: int = 0
    path: Path | None = None

    @staticmethod
    def load(path: str | Path) -> EnergyModel:
        p = Path(path)
        m = EnergyModel(path=p)
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            m.theta = np.asarray(d["theta"], float)
            m.P = np.asarray(d["P"], float)
            m.samples = int(d.get("samples", 0))
        return m

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"theta": self.theta.tolist(), "P": self.P.tolist(), "samples": self.samples}
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    def estimate(self, path_m: float, manipulations: int, duration_s: float) -> float:
        x = np.array([duration_s, path_m, float(manipulations)])
        return float(max(0.0, x @ self.theta))

    def update(self, path_m: float, manipulations: int, duration_s: float, used_pct: float) -> None:
        """一个任务结束：实际耗电（百分点）。电量读数有噪声，负值 / 离谱值丢弃。"""
        if not (0.0 <= used_pct <= 50.0) or duration_s <= 0:
            return
        x = np.array([duration_s, path_m, float(manipulations)])
        Px = self.P @ x
        k = Px / (self.forget + x @ Px)
        self.theta = np.maximum(self.theta + k * (used_pct - x @ self.theta), 0.0)
        self.P = (self.P - np.outer(k, Px)) / self.forget
        self.samples += 1
        self.save()

    def enough(
        self, soc_pct: float, task_pct: float, return_path_m: float, reserve_pct: float = 10.0
    ) -> bool:
        back = self.estimate(return_path_m, 0, return_path_m / 0.2)  # 按 0.2 m/s 回充电桩
        return soc_pct - task_pct - back >= reserve_pct
