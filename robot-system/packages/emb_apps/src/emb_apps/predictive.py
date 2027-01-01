"""预测性维护（产业级清单 1.10）：舵机温度 / 电流 / 跟踪误差的趋势与变点，在坏之前换。

- `Trend`：指数加权的线性趋势（每小时变化率），外推到阈值的剩余时间（例如"约 36 小时后温度常态超过 60 °C"）；
- `Cusum`：双侧 CUSUM 变点检测（Page 1954）：均值相对基线持续偏移超过 `k` 个标准差、累计超过 `h` → 报警
  （齿轮磨损表现为同样动作的电流逐渐升高；比单次阈值更早、更少误报）；
- `ComponentHealth`：每个部件一组指标；`report()` 给出健康分（0 ~ 1）与建议（"左臂 3 号舵机：电流较基线升高 18%，建议检查"）。

数据来源：`emb_hal.so101` 的遥测（温度、电流、电压）与控制循环的跟踪误差；每条任务的统计量（平均值）喂进来，
不需要高频数据。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Trend:
    """y ≈ a + b·t 的指数遗忘最小二乘（半衰期 `half_life_h`）。"""

    half_life_h: float = 72.0
    _S: list[float] = field(default_factory=lambda: [0.0] * 6)  # w, wt, wtt, wy, wty, wyy

    def add(self, t_h: float, y: float) -> None:
        lam = 0.5 ** (1.0 / max(self.half_life_h, 1e-6))
        w, wt, wtt, wy, wty, wyy = self._S
        # 每来一个样本对旧样本整体衰减一次（样本间隔约 1 小时时，半衰期单位即小时）
        self._S = [
            w * lam + 1,
            wt * lam + t_h,
            wtt * lam + t_h * t_h,
            wy * lam + y,
            wty * lam + t_h * y,
            wyy * lam + y * y,
        ]

    def slope_per_h(self) -> float:
        w, wt, wtt, wy, wty, _ = self._S
        den = w * wtt - wt * wt
        return 0.0 if abs(den) < 1e-12 else (w * wty - wt * wy) / den

    def value_at(self, t_h: float) -> float:
        w, wt, wtt, wy, wty, _ = self._S
        b = self.slope_per_h()
        a = (wy - b * wt) / w if w else 0.0
        return a + b * t_h

    def hours_to(self, threshold: float, now_h: float) -> float | None:
        b = self.slope_per_h()
        cur = self.value_at(now_h)
        if cur >= threshold:
            return 0.0
        if b <= 1e-9:
            return None
        return (threshold - cur) / b


@dataclass
class Cusum:
    k: float = 0.5  # 允许偏移（标准差的倍数）
    # 报警阈值（标准差的倍数）。h = 5 时（基线 σ 用 30 个样本估计）30 个无变化样本内误报率实测约 15%，
    # 维护告警误报太多会被忽略；h = 8 时误报 < 2%，对 2.4σ 的偏移仍在 ~5 个样本内检出
    h: float = 8.0
    warmup: int = 20
    sd_floor_rel: float = 0.02  # 基线标准差下限（相对均值；传感器分辨率 / 量化噪声的下限）
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    pos: float = 0.0
    neg: float = 0.0
    alarm: str = ""

    def add(self, x: float) -> str:
        """返回 "up" / "down" / ""。基线用前 `warmup` 个样本估计（之后固定）。"""
        self.n += 1
        if self.n <= self.warmup:
            d = x - self.mean
            self.mean += d / self.n
            self.m2 += d * (x - self.mean)
            return ""
        # 基线标准差下限：warmup 很小时样本标准差波动大（30 个样本的 σ 估计可偏小 20% 以上），偏小会使 z 放大、
        # 在没有变化时也报警。取 max(样本 σ, sd_floor_rel · |均值|)，并用小样本修正（除以 c4 的近似 1 − 1/(4n)）
        n = max(self.warmup, 2)
        sd = math.sqrt(self.m2 / (n - 1)) / (1.0 - 1.0 / (4 * n))
        sd = max(sd, self.sd_floor_rel * abs(self.mean), 1e-9)
        z = (x - self.mean) / sd
        self.pos = max(0.0, self.pos + z - self.k)
        self.neg = max(0.0, self.neg - z - self.k)
        if self.pos > self.h:
            self.alarm = "up"
        elif self.neg > self.h:
            self.alarm = "down"
        return self.alarm

    def reset_alarm(self) -> None:
        self.pos = self.neg = 0.0
        self.alarm = ""


@dataclass
class Metric:
    name: str
    limit: float  # 超过即不健康（例如温度 65 °C）
    trend: Trend = field(default_factory=Trend)
    cusum: Cusum = field(default_factory=Cusum)
    last: float = float("nan")


@dataclass
class FleetHealthMonitor:
    """把手臂遥测（`arm.telemetry() -> {"temperature_c": [...], "voltage_v": [...], "load_permille": [...]}`）
    按关节拆成部件，定期（默认每 10 分钟）采样一次进趋势 / 变点模型；接到服务健康监控，给出 warning（不停机）。"""

    limits: dict[str, float] = field(
        default_factory=lambda: {"temperature_c": 65.0, "load_permille": 800.0}
    )
    period_s: float = 600.0
    components: dict[str, ComponentHealth] = field(default_factory=dict)
    _last: float = -1e18
    t0: float | None = None

    def sample(self, arms: dict[str, object], now_s: float) -> bool:
        if now_s - self._last < self.period_s:
            return False
        self._last = now_s
        if self.t0 is None:
            self.t0 = now_s
        t_h = (now_s - self.t0) / 3600.0
        for arm_name, arm in arms.items():
            fn = getattr(arm, "telemetry", None)
            if not callable(fn):
                continue
            try:
                tel = fn()
            except Exception:
                continue
            for metric, limit in self.limits.items():
                for j, v in enumerate(tel.get(metric, []) or []):
                    key = f"{arm_name} 臂 {j + 1} 号舵机"
                    ch = self.components.get(key)
                    if ch is None:
                        ch = self.components[key] = ComponentHealth(key)
                    if metric not in ch.metrics:
                        ch.add_metric(metric, limit)
                    ch.observe(metric, t_h, float(v))
        return True

    def issues(self, now_s: float) -> list[dict[str, str]]:
        if self.t0 is None:
            return []
        t_h = (now_s - self.t0) / 3600.0
        out = []
        for ch in self.components.values():
            rep = ch.report(t_h)
            for a in rep["advice"]:  # type: ignore[union-attr]
                out.append({"severity": "warning", "source": "maintenance", "message": str(a)})
        return out


@dataclass
class ComponentHealth:
    component: str
    metrics: dict[str, Metric] = field(default_factory=dict)

    def add_metric(self, name: str, limit: float) -> None:
        self.metrics[name] = Metric(name, limit)

    def observe(self, name: str, t_h: float, value: float) -> None:
        m = self.metrics[name]
        m.trend.add(t_h, value)
        m.cusum.add(value)
        m.last = value

    def report(self, now_h: float, horizon_h: float = 168.0) -> dict[str, object]:
        advice, score = [], 1.0
        for m in self.metrics.values():
            eta = m.trend.hours_to(m.limit, now_h)
            if m.last >= m.limit:
                score = min(score, 0.2)
                advice.append(f"{self.component} {m.name} 已超过上限（{m.last:.1f} ≥ {m.limit}）")
            elif eta is not None and eta < horizon_h:
                score = min(score, 0.5 + 0.5 * eta / horizon_h)
                advice.append(f"{self.component} {m.name} 约 {eta:.0f} 小时后达到上限 {m.limit}")
            if m.cusum.alarm == "up":
                pct = (m.last - m.cusum.mean) / abs(m.cusum.mean) * 100 if m.cusum.mean else 0.0
                score = min(score, 0.6)
                advice.append(f"{self.component} {m.name} 较基线持续升高 {pct:.0f}%，建议检查")
        return {"component": self.component, "health": round(score, 3), "advice": advice}
