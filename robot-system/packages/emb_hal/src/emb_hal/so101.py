"""SO-101 机械臂适配器（基于 LeRobot 0.6 驱动，ADR-0010 / ADR-0029）。

**状态：已按 lerobot 0.6.1 源码核对接口，未在真机验证。** 核对内容（2026-10-31，`lerobot/robots/so_follower`、
`lerobot/teleoperators/so_leader`、`lerobot/motors/feetech/tables.py`）：

- 从臂 `lerobot.robots.so_follower.SOFollower(SOFollowerRobotConfig(...))`；主臂
  `lerobot.teleoperators.so_leader.SOLeader(SOLeaderTeleopConfig(...))`。0.3 时代的
  `lerobot.robots.so101_follower` 已不存在（旧适配器在 0.6 上 import 即失败）。
- `connect(calibrate=False)`：不走 LeRobot 的交互式标定（运行中不允许 `input()` 阻塞）；标定由
  `tools/calibrate.py so101` 单独完成，标定文件 `<calibration_dir>/<device_id>.json`。
- 读数：`get_observation()`（从臂）/ `get_action()`（主臂）返回 `{关节}.pos`。`use_degrees=True` 时
  前 5 个关节为**相对标定中位**的角度（`(raw − mid) × 360 / 4095`），夹爪为 0 ~ 100（标定行程的百分比）。
- 写入：`send_action({关节}.pos)` 返回实际下发值（`max_relative_target` 会裁剪单步增量）。
- 遥测：`bus.sync_read(寄存器, normalize=False)`。STS3215 单位：Present_Temperature °C、
  Present_Voltage 0.1 V、Present_Load 0.1 %（bit 10 方向位已由驱动解码为符号）、Present_Current 6.5 mA、
  Status 位掩码（bit0 电压、1 传感器、2 温度、3 电流、5 过载）。

坐标约定：本项目一律弧度，零位与方向按 URDF。LeRobot 的零位是"标定时手动摆的中位"，与 URDF 零位不同，
所以每个关节 `q_urdf = sign × deg2rad(v) + offset`；`joint_signs` / `joint_offsets_rad` 由标定向导
（`tools/calibrate.py so101-zero`）对照 URDF 零位姿态测得。夹爪按 `gripper_range_rad` 线性映射。

设计要点：
- lerobot 只在本模块中 import，且在 `connect()` 时才导入；测试用 `device_factory` 注入假设备，不需要 lerobot。
- 关节限位必须来自标定后的配置；本模块只做设备层的最后一道裁剪，不做安全判断。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import ConfigError, DeviceNotConnectedError, HardwareError, ValidationError
from emb_core.registry import BuildContext
from emb_core.types import JointCommand, JointState

DEFAULT_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# STS3215 遥测寄存器：键 → (寄存器名, 换算系数)。名字与 lerobot/motors/feetech/tables.py 一致。
TELEMETRY_REGISTERS: dict[str, tuple[str, float]] = {
    "temperature_c": ("Present_Temperature", 1.0),
    "voltage_v": ("Present_Voltage", 0.1),
    "load_permille": ("Present_Load", 1.0),
    "current_ma": ("Present_Current", 6.5),
}
# Status 寄存器位（舵机自身检测到的故障；置位时舵机可能已卸力）
STATUS_BITS: dict[int, str] = {0: "电压", 1: "传感器", 2: "过温", 3: "过流", 5: "过载"}

DeviceFactory = Callable[[str, dict[str, Any]], Any]


def lerobot_device(role: str, kwargs: dict[str, Any]) -> Any:
    """按 lerobot 0.6 接口创建从臂 / 主臂对象（不连接）。"""
    try:
        if role == "follower":
            from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

            return SOFollower(SOFollowerRobotConfig(**kwargs))
        from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

        leader_keys = ("port", "id", "calibration_dir", "use_degrees", "num_read_retries")
        return SOLeader(SOLeaderTeleopConfig(**{k: kwargs[k] for k in leader_keys if k in kwargs}))
    except ImportError as exc:
        raise ConfigError(
            f"需要 lerobot ≥ 0.6（lerobot.robots.so_follower）：uv sync --extra so101（{exc}）"
        ) from exc


class SO101Arm:
    """SO-101 从臂（follower）或主臂（leader，只读）。"""

    def __init__(
        self,
        name: str = "main",
        port: str | None = None,
        role: str = "follower",
        device_id: str | None = None,
        joint_names: Sequence[str] = DEFAULT_JOINTS,
        lower_rad: Sequence[float] | None = None,
        upper_rad: Sequence[float] | None = None,
        gripper_joint: str | None = "gripper",
        gripper_range_rad: Sequence[float] = (0.0, 1.5),
        lerobot_uses_degrees: bool = True,
        joint_signs: Sequence[float] | None = None,
        joint_offsets_rad: Sequence[float] | None = None,
        require_zero_calibration: bool = False,
        calibration_dir: str | None = None,
        max_relative_target_deg: float | None = None,
        num_read_retries: int = 2,
        load_to_nm: float | None = None,
        max_temperature_c: float = 60.0,
        min_voltage_v: float = 6.0,
        max_current_ma: float | None = None,
        chain: Any = None,
        gripper: Mapping[str, Any] | None = None,
        clock: Clock | None = None,
        device_factory: DeviceFactory | None = None,
    ) -> None:
        # chain / gripper：整机平台（emb_apps.platform）读取的运动学链与夹爪描述，设备层只保存不使用
        # load_to_nm：舵机额定负载对应的力矩（N·m），标定后填写；为 None 时不上报 effort_nm，
        # 安全配置中 require_effort=true 会因此急停（防止"以为有力矩保护、其实没有数据"）。
        if not port:
            raise ConfigError(f"SO-101 {name} 需要配置串口 port（例如 /dev/so101_follower）")
        if role not in ("follower", "leader"):
            raise ConfigError(f"role 只能是 follower 或 leader：{role}")
        n = len(joint_names)
        if (
            lower_rad is None
            or upper_rad is None
            or any(v is None for v in [*lower_rad, *upper_rad])
        ):
            raise ConfigError(f"SO-101 {name} 的关节限位未标定（lower_rad / upper_rad 为空）")
        self.name = name
        self._port = port
        self._role = role
        self._id = device_id or name
        self._names = tuple(joint_names)
        self._lower = np.asarray(lower_rad, dtype=np.float64).reshape(n)
        self._upper = np.asarray(upper_rad, dtype=np.float64).reshape(n)
        if np.any(self._lower >= self._upper):
            raise ConfigError(f"SO-101 {name} 的关节限位应 lower_rad < upper_rad")
        self._gripper_idx = (
            self._names.index(gripper_joint) if gripper_joint in self._names else None
        )
        self._gripper_range = (float(gripper_range_rad[0]), float(gripper_range_rad[1]))
        if self._gripper_range[0] == self._gripper_range[1]:
            raise ConfigError("gripper_range_rad 两端不能相同")
        self._degrees = bool(lerobot_uses_degrees)
        if require_zero_calibration and (
            joint_signs is None
            or joint_offsets_rad is None
            or any(v is None for v in [*joint_signs, *joint_offsets_rad])
        ):
            # 真机配置打开：LeRobot 中位 ≠ URDF 零位，没测过符号 / 偏置时 IK 算出的角度会把手臂送到错误位置
            raise ConfigError(
                f"SO-101 {name} 未做零位标定（joint_signs / joint_offsets_rad 为空）："
                "运行 tools/calibrate_so101.py zero"
            )
        self._signs = self._vec_or(joint_signs, 1.0, n, "joint_signs")
        if not np.all(np.isin(self._signs, (-1.0, 1.0))):
            raise ConfigError(f"joint_signs 只能是 ±1：{self._signs.tolist()}")
        self._offsets = self._vec_or(joint_offsets_rad, 0.0, n, "joint_offsets_rad")
        self._calibration_dir = calibration_dir
        self._max_rel_deg = (
            None if max_relative_target_deg is None else float(max_relative_target_deg)
        )
        self._retries = int(num_read_retries)
        self._load_to_nm = None if load_to_nm is None else float(load_to_nm)
        self._max_temp_c = float(max_temperature_c)
        self._min_voltage_v = float(min_voltage_v)
        self._max_current_ma = None if max_current_ma is None else float(max_current_ma)
        self.chain = chain
        self.gripper = dict(gripper) if gripper else None
        self._clock = clock or MonotonicClock()
        self._factory = device_factory or lerobot_device
        self._device: Any = None
        self._last_stamp = -math.inf
        self.last_sent_rad: np.ndarray | None = None
        self.last_command_clipped = False  # 最近一次指令是否被 LeRobot 的 max_relative_target 裁剪

    @staticmethod
    def _vec_or(v: Sequence[float] | None, default: float, n: int, what: str) -> np.ndarray:
        if v is None:
            return np.full(n, default, dtype=np.float64)
        a = np.asarray(v, dtype=np.float64)
        if a.shape != (n,):
            raise ConfigError(f"{what} 应有 {n} 个值，实际 {a.shape}")
        return a

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: BuildContext) -> SO101Arm:
        return cls(clock=ctx.clock, **cfg)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._names

    @property
    def is_connected(self) -> bool:
        return self._device is not None

    @property
    def role(self) -> str:
        return self._role

    def device_kwargs(self) -> dict[str, Any]:
        """传给 LeRobot 配置类的参数（自检报告与测试用）。"""
        kw: dict[str, Any] = {
            "port": self._port,
            "id": self._id,
            "use_degrees": self._degrees,
            "num_read_retries": self._retries,
        }
        if self._calibration_dir:
            kw["calibration_dir"] = Path(self._calibration_dir).expanduser()
        if self._role == "follower":
            kw["disable_torque_on_disconnect"] = True
            kw["max_relative_target"] = self._max_rel_deg
        return kw

    # ---------------------------------------------------------------- 单位换算

    def _to_rad(self, values: np.ndarray) -> np.ndarray:
        raw = np.asarray(values, dtype=np.float64)
        body = np.deg2rad(raw) if self._degrees else raw.copy()
        out: np.ndarray = np.asarray(self._signs * body + self._offsets, dtype=np.float64)
        if self._gripper_idx is not None:
            lo, hi = self._gripper_range
            out[self._gripper_idx] = lo + (float(raw[self._gripper_idx]) / 100.0) * (hi - lo)
        return out

    def _from_rad(self, q_rad: np.ndarray) -> np.ndarray:
        q = np.asarray(q_rad, dtype=np.float64)
        body = (q - self._offsets) * self._signs
        out: np.ndarray = np.asarray(np.rad2deg(body) if self._degrees else body, dtype=np.float64)
        if self._gripper_idx is not None:
            lo, hi = self._gripper_range
            out[self._gripper_idx] = (float(q[self._gripper_idx]) - lo) / (hi - lo) * 100.0
        return out

    # ---------------------------------------------------------------- 生命周期

    def connect(self) -> None:
        if self._device is not None:
            return
        device = self._factory(self._role, self.device_kwargs())
        # 先查标定文件再连接：没有标定时 LeRobot 的 configure() 会按出厂零位上力矩，不能让它发生
        if not getattr(device, "calibration", None):
            path = getattr(device, "calibration_fpath", f"<calibration_dir>/{self._id}.json")
            raise ConfigError(
                f"SO-101 {self.name} 没有 LeRobot 标定文件 {path}；先运行 "
                f"tools/calibrate.py so101 --port {self._port} --id {self._id}"
            )
        try:
            device.connect(calibrate=False)
        except Exception as exc:
            raise HardwareError(f"SO-101 {self.name} 连接失败（{self._port}）：{exc}") from exc
        if not bool(getattr(device, "is_calibrated", False)):
            # 舵机 EEPROM 里的零位 / 行程与标定文件不一致（换过舵机、在别的电脑上重新标定过）
            try:
                device.disconnect()
            finally:
                raise ConfigError(
                    f"SO-101 {self.name} 舵机内的标定与文件不一致；重新运行 tools/calibrate.py so101"
                )
        self._device = device

    def disconnect(self) -> None:
        if self._device is None:
            return
        try:
            self._device.disconnect()
        finally:
            self._device = None

    # ---------------------------------------------------------------- 读写

    def _require(self) -> Any:
        if self._device is None:
            raise DeviceNotConnectedError(f"SO-101 {self.name} 未连接")
        return self._device

    def read_raw(self) -> np.ndarray:
        """LeRobot 单位的关节读数（度 / 夹爪 0 ~ 100），标定向导用。"""
        device = self._require()
        try:
            raw = device.get_observation() if self._role == "follower" else device.get_action()
        except Exception as exc:
            raise HardwareError(f"SO-101 {self.name} 读取失败：{exc}") from exc
        try:
            return np.array([float(raw[f"{j}.pos"]) for j in self._names], dtype=np.float64)
        except KeyError as exc:
            raise HardwareError(f"SO-101 返回的数据缺少关节 {exc}，请核对 joint_names") from exc

    def read_state(self) -> JointState:
        values = self.read_raw()
        stamp = max(self._clock.now_s(), self._last_stamp)
        self._last_stamp = stamp
        effort = self._read_effort(self._device) if self._role == "follower" else None
        return JointState(
            names=self._names, position_rad=self._to_rad(values), effort_nm=effort, stamp_s=stamp
        )

    # ---------------------------------------------------------------- 舵机遥测（方案 6.4.5、6.4.6）

    def _read_register(self, device: Any, register: str) -> np.ndarray | None:
        """同步读一个寄存器的原始值（已解码符号位，未归一化）。读取失败返回 None。"""
        bus = getattr(device, "bus", None)
        read = getattr(bus, "sync_read", None)
        if not callable(read):
            return None
        try:
            raw = read(register, list(self._names), normalize=False, num_retry=self._retries)
            return np.array([float(raw[j]) for j in self._names], dtype=np.float64)
        except Exception:  # 遥测失败不影响位置读取；由安全链的 require_effort 决定是否急停
            return None

    def _read_effort(self, device: Any) -> np.ndarray | None:
        """Present_Load 为 ±1000（千分比额定负载）；换算为 N·m：× `load_to_nm`。"""
        if self._load_to_nm is None:
            return None
        load = self._read_register(device, "Present_Load")
        return None if load is None else load / 1000.0 * self._load_to_nm

    def telemetry(self) -> dict[str, list[float]]:
        """温度（°C）、电压（V）、负载（千分比）、电流（mA）、Status 位掩码；读不到的项为空列表。"""
        device = self._require()
        out: dict[str, list[float]] = {}
        for key, (reg, scale) in TELEMETRY_REGISTERS.items():
            v = self._read_register(device, reg)
            out[key] = [] if v is None else (v * scale).tolist()
        st = self._read_register(device, "Status")
        out["status"] = [] if st is None else st.tolist()
        return out

    def check_telemetry(self) -> list[str]:
        """温度 / 电压 / 电流越界或舵机报故障时返回问题列表（空 = 正常）。"""
        t = self.telemetry()
        problems = []
        temps = t.get("temperature_c", [])
        if temps and max(temps) > self._max_temp_c:
            j = self._names[int(np.argmax(temps))]
            problems.append(
                f"{j} 舵机温度 {max(temps):.0f}°C > {self._max_temp_c:.0f}°C，停止实验休息（方案 6.4.6）"
            )
        volts = t.get("voltage_v", [])
        if volts and min(volts) < self._min_voltage_v:
            problems.append(f"舵机电压 {min(volts):.1f} V < {self._min_voltage_v:.1f} V")
        cur = t.get("current_ma", [])
        if (
            cur
            and self._max_current_ma is not None
            and max(abs(c) for c in cur) > self._max_current_ma
        ):
            i = int(np.argmax(np.abs(cur)))
            problems.append(
                f"{self._names[i]} 舵机电流 {abs(cur[i]):.0f} mA > {self._max_current_ma:.0f} mA（堵转 / 碰撞？）"
            )
        for j, s in zip(self._names, t.get("status", []), strict=False):
            bits = [txt for b, txt in STATUS_BITS.items() if int(s) & (1 << b)]
            if bits:
                problems.append(f"{j} 舵机报故障：{'、'.join(bits)}（Status=0x{int(s):02x}）")
        if not temps and not volts:
            problems.append("读不到舵机遥测（温度 / 电压），不能确认舵机状态")
        return problems

    def send_command(self, cmd: JointCommand) -> None:
        device = self._require()
        if cmd.num_joints != len(self._names):
            raise ValidationError(
                f"SO-101 有 {len(self._names)} 个关节，指令维度为 {cmd.num_joints}"
            )
        if self._role == "leader":
            raise HardwareError("主臂（leader）是只读设备，不能下发指令")
        # hold：保持当前位置；否则做设备层最后一道硬限位裁剪
        target = (
            self.read_state().position_rad
            if cmd.hold
            else np.clip(cmd.position_rad, self._lower, self._upper)
        )
        raw = self._from_rad(np.asarray(target, dtype=np.float64))
        action = {f"{j}.pos": float(v) for j, v in zip(self._names, raw, strict=True)}
        try:
            sent = device.send_action(action)
        except Exception as exc:
            raise HardwareError(f"SO-101 {self.name} 下发失败：{exc}") from exc
        if isinstance(sent, Mapping) and all(f"{j}.pos" in sent for j in self._names):
            got = np.array([float(sent[f"{j}.pos"]) for j in self._names])
            self.last_command_clipped = bool(np.any(np.abs(got - raw) > 1e-6))
            self.last_sent_rad = self._to_rad(got)
        else:
            self.last_command_clipped = False
            self.last_sent_rad = np.asarray(target, dtype=np.float64)
