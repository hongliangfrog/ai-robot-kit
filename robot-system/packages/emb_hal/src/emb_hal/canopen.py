"""CANopen 主站（平台缺口 G8）：NMT、SDO（加速传输）、PDO、CiA 402 驱动器状态机，底盘驱动。

总线抽象 `CanBus`：`send(can_id, data)` / `recv(timeout_s) -> (can_id, data) | None`。
- `PythonCanBus`：`python-can`（socketcan / pcan / kvaser 等），按需导入；
- `LoopbackBus`：测试用；可挂"虚拟从站"回调模拟驱动器。

CiA 301：
- NMT（COB-ID 0x000）：start / stop / pre-operational / reset；
- SDO（0x600 + node 请求，0x580 + node 应答）：加速上传 / 下载（≤ 4 字节），应答超时 / abort 抛 `HardwareError`；
- RPDO1（0x200 + node）：控制字 + 目标速度；TPDO1（0x180 + node）：状态字 + 实际速度；
- 心跳（0x700 + node）：从站状态，超时判离线。

CiA 402（驱动器）：状态字 → 状态（Switch on disabled / Ready / Switched on / Operation enabled / Fault …），
`enable()` 按 shutdown → switch on → enable operation 推进；`fault_reset()`；速度模式（0x6060 = 3，0x60FF 目标速度）。

`CanopenBase`：多驱动轮底盘（`base_kinematics` 逆解 → 各轮速度，编码器 → 正解里程计），实现 `Base` 协议；
`send_velocity` 超过 `cmd_timeout_s` 未刷新 → `watchdog()` 自动停车（服务线程周期调用）。
"""

from __future__ import annotations

import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from emb_core.errors import DeviceNotConnectedError, HardwareError
from emb_core.types import BaseState, BaseVelocity, Pose2D

Frame = tuple[int, bytes]

NMT_START, NMT_STOP, NMT_PREOP, NMT_RESET, NMT_RESET_COMM = 0x01, 0x02, 0x80, 0x81, 0x82


class CanBus:
    def send(self, can_id: int, data: bytes) -> None:  # pragma: no cover - 接口
        raise NotImplementedError

    def recv(self, timeout_s: float) -> Frame | None:  # pragma: no cover - 接口
        raise NotImplementedError


class LoopbackBus(CanBus):
    """发送的帧交给挂在总线上的虚拟从站（`attach(fn)`，fn(can_id, data) -> [回复帧]），回复进入接收队列。"""

    def __init__(self) -> None:
        self.nodes: list[Callable[[int, bytes], list[Frame]]] = []
        self.rx: deque[Frame] = deque()
        self.sent: list[Frame] = []
        self.lock = threading.Lock()

    def attach(self, fn: Callable[[int, bytes], list[Frame]]) -> None:
        self.nodes.append(fn)

    def inject(self, can_id: int, data: bytes) -> None:
        with self.lock:
            self.rx.append((can_id, bytes(data)))

    def send(self, can_id: int, data: bytes) -> None:
        if len(data) > 8:
            raise ValueError("CAN 帧数据最多 8 字节")
        self.sent.append((can_id, bytes(data)))
        for fn in self.nodes:
            for f in fn(can_id, bytes(data)):
                self.inject(*f)

    def recv(self, timeout_s: float) -> Frame | None:
        with self.lock:
            return self.rx.popleft() if self.rx else None


class PythonCanBus(CanBus):
    def __init__(
        self, channel: str = "can0", interface: str = "socketcan", bitrate: int = 500000
    ) -> None:
        import can  # 可选依赖

        self._bus = can.interface.Bus(channel=channel, interface=interface, bitrate=bitrate)
        self._can = can

    def send(self, can_id: int, data: bytes) -> None:
        self._bus.send(self._can.Message(arbitration_id=can_id, data=data, is_extended_id=False))

    def recv(self, timeout_s: float) -> Frame | None:
        m = self._bus.recv(timeout_s)
        return None if m is None else (int(m.arbitration_id), bytes(m.data))


# ---------------------------------------------------------------- CiA 301


class CanopenNode:
    def __init__(
        self,
        bus: CanBus,
        node_id: int,
        sdo_timeout_s: float = 0.2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 1 <= node_id <= 127:
            raise ValueError("节点号应在 1 ~ 127")
        self.bus = bus
        self.id = int(node_id)
        self.sdo_timeout_s = float(sdo_timeout_s)
        self.clock = clock
        self.last_heartbeat: float | None = None
        self.nmt_state: int | None = None
        self.statusword = 0
        self.velocity_actual = 0
        self.position_actual = 0

    def nmt(self, cmd: int) -> None:
        self.bus.send(0x000, bytes([cmd, self.id]))

    def _wait_sdo(self) -> bytes:
        t0 = self.clock()
        while self.clock() - t0 < self.sdo_timeout_s:
            f = self.bus.recv(0.01)
            if f is None:
                if isinstance(self.bus, LoopbackBus):
                    break
                continue
            cid, data = f
            if cid == 0x580 + self.id:
                if data[0] == 0x80:
                    code = struct.unpack_from("<I", data, 4)[0]
                    raise HardwareError(f"节点 {self.id} SDO abort 0x{code:08X}")
                return data
            self.dispatch(cid, data)  # 其他帧（PDO / 心跳）顺便处理
        raise HardwareError(f"节点 {self.id} SDO 应答超时")

    def sdo_read(self, index: int, sub: int = 0) -> int:
        self.bus.send(0x600 + self.id, struct.pack("<BHB4x", 0x40, index, sub))
        d = self._wait_sdo()
        if d[0] & 0xE0 != 0x40 or not d[0] & 0x02:
            raise HardwareError(f"节点 {self.id} SDO 上传只支持加速传输（应答 0x{d[0]:02X}）")
        # e=1（加速）；s=1 时 n = 未用字节数（bit 2~3）
        n = 4 - ((d[0] >> 2) & 0x3) if d[0] & 0x01 else 4
        return int.from_bytes(d[4 : 4 + n], "little", signed=False)

    def sdo_write(self, index: int, sub: int, value: int, size: int) -> None:
        if size not in (1, 2, 4):
            raise ValueError("加速下载只支持 1 / 2 / 4 字节")
        cmd = 0x23 | ((4 - size) << 2)
        payload = (value & ((1 << (8 * size)) - 1)).to_bytes(size, "little") + bytes(4 - size)
        self.bus.send(0x600 + self.id, struct.pack("<BHB", cmd, index, sub) + payload)
        d = self._wait_sdo()
        if d[0] != 0x60:
            raise HardwareError(f"节点 {self.id} SDO 下载应答异常 0x{d[0]:02X}")

    def dispatch(self, cid: int, data: bytes) -> None:
        if cid == 0x700 + self.id and data:
            self.nmt_state, self.last_heartbeat = data[0], self.clock()
        elif cid == 0x180 + self.id and len(data) >= 6:
            self.statusword, self.velocity_actual = struct.unpack_from("<Hi", data, 0)
        elif cid == 0x280 + self.id and len(data) >= 4:
            (self.position_actual,) = struct.unpack_from("<i", data, 0)

    def online(self, timeout_s: float = 0.5) -> bool:
        return self.last_heartbeat is not None and self.clock() - self.last_heartbeat < timeout_s


# ---------------------------------------------------------------- CiA 402


def cia402_state(sw: int) -> str:
    if sw & 0x4F == 0x00:
        return "not_ready"
    if sw & 0x4F == 0x40:
        return "switch_on_disabled"
    if sw & 0x6F == 0x21:
        return "ready_to_switch_on"
    if sw & 0x6F == 0x23:
        return "switched_on"
    if sw & 0x6F == 0x27:
        return "operation_enabled"
    if sw & 0x6F == 0x07:
        return "quick_stop_active"
    if sw & 0x4F == 0x0F:
        return "fault_reaction_active"
    if sw & 0x4F == 0x08:
        return "fault"
    return "unknown"


CW_SHUTDOWN, CW_SWITCH_ON, CW_ENABLE, CW_DISABLE_VOLTAGE, CW_QUICK_STOP, CW_FAULT_RESET = (
    0x06,
    0x07,
    0x0F,
    0x00,
    0x02,
    0x80,
)
MODE_PROFILE_VELOCITY = 3


class Cia402Drive:
    def __init__(self, node: CanopenNode, counts_per_rad_s: float = 1.0) -> None:
        self.node = node
        self.k = float(counts_per_rad_s)  # 驱动器速度单位 / (rad/s)
        self._cw = 0

    @property
    def state(self) -> str:
        return cia402_state(self.node.statusword)

    def _rpdo(self, cw: int, vel_counts: int) -> None:
        self._cw = cw
        self.node.bus.send(0x200 + self.node.id, struct.pack("<Hi", cw & 0xFFFF, int(vel_counts)))

    def configure_velocity_mode(self) -> None:
        self.node.sdo_write(0x6060, 0, MODE_PROFILE_VELOCITY, 1)

    def read_statusword(self) -> int:
        """SDO 读 0x6041（状态字）。TPDO 尚未开始发送时用它初始化状态（驱动器只在状态变化 / 同步时发 TPDO）。"""
        self.node.statusword = self.node.sdo_read(0x6041, 0) & 0xFFFF
        return self.node.statusword

    def step_enable(self) -> str:
        """推进一次状态机（周期调用，直到 operation_enabled）。"""
        s = self.state
        if s == "not_ready":
            # 还没收到过状态字（上电后 TPDO 未发）：主动查询一次；
            # CiA 402 "Not ready to switch on" 是驱动器自检中的瞬态，查询后通常已到 switch_on_disabled
            try:
                self.read_statusword()
            except HardwareError:
                return s
            s = self.state
        if s in ("fault",):
            self._rpdo(CW_FAULT_RESET, 0)
        elif s in ("quick_stop_active", "fault_reaction_active"):
            # CiA 402：Quick Stop Active 只能经 "Disable Voltage" 回到 Switch On Disabled，再走正常使能流程
            # （旧实现不处理这个状态：一次快速停车之后驱动器永远无法重新使能，只能断电）
            self._rpdo(CW_DISABLE_VOLTAGE, 0)
        elif s == "switch_on_disabled":
            self._rpdo(CW_SHUTDOWN, 0)
        elif s == "ready_to_switch_on":
            self._rpdo(CW_SWITCH_ON, 0)
        elif s == "switched_on":
            self._rpdo(CW_ENABLE, 0)
        return s

    def set_velocity(self, rad_s: float) -> None:
        if self.state != "operation_enabled":
            raise HardwareError(f"节点 {self.node.id} 未使能（{self.state}）")
        self._rpdo(CW_ENABLE, int(round(rad_s * self.k)))

    def quick_stop(self) -> None:
        self._rpdo(CW_QUICK_STOP, 0)

    def disable(self) -> None:
        self._rpdo(CW_DISABLE_VOLTAGE, 0)

    @property
    def velocity_rad_s(self) -> float:
        return self.node.velocity_actual / self.k if self.k else 0.0


# ---------------------------------------------------------------- 底盘


@dataclass(frozen=True)
class CanopenBaseConfig:
    node_ids: tuple[int, ...] = (1, 2)
    counts_per_rad_s: float = 1.0
    max_wheel_rad_s: float = 20.0
    cmd_timeout_s: float = 0.3
    heartbeat_timeout_s: float = 0.5
    enable_timeout_s: float = 2.0
    # 加固第 2 轮（与 SerialBase 同等的失效保护）：
    stale_timeout_s: float = (
        0.3  # 超过它没收到任何驱动器的 TPDO → read_state 抛 HardwareError（总线掉线）
    )
    watchdog_hz: float = (
        50.0  # 后台线程：收帧 + 指令超时刹停 + 故障检测；0 = 不启动（由调用方驱动 poll / watchdog）
    )


class CanopenBase:
    """`model`：`emb_core.base_kinematics` 的 DiffDrive / Mecanum / Omni（轮序与 node_ids 一致）。"""

    name = "canopen_base"

    def __init__(
        self,
        bus: CanBus,
        model: Any,
        config: CanopenBaseConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.bus = bus
        self.model = model
        self.cfg = config or CanopenBaseConfig()
        self.clock = clock
        self.sleep = sleep
        self.nodes = [CanopenNode(bus, n, clock=clock) for n in self.cfg.node_ids]
        self.drives = [Cia402Drive(n, self.cfg.counts_per_rad_s) for n in self.nodes]
        self._connected = False
        self._pose = (0.0, 0.0, 0.0)
        self._vel = (0.0, 0.0, 0.0)
        self._t_odom: float | None = None
        self._t_cmd: float | None = None
        self._t_rx: float | None = None  # 最近一次收到驱动器 TPDO 的时刻
        self._stopped = True
        self.fault = ""  # 非空 = 驱动器故障 / 心跳丢失（锁存，reset_fault 清除）
        self.lock = threading.RLock()
        self._running = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any], ctx: Any) -> CanopenBase:
        """注册表入口（`robot.base: {type: canopen, ...}`，docs/history/integration-readiness-todo.md P2-1）：

        base:
          type: canopen
          bus: {interface: socketcan, channel: can0, bitrate: 500000}   # interface: loopback → 虚拟从站（测试 / 演练）
          kinematics: {type: diff, wheel_radius: 0.08, track: 0.42}     # diff | mecanum | omni
          node_ids: [1, 2]                                              # 与运动学轮序一致
          counts_per_rad_s: 1.0
          cmd_timeout_s: 0.3
          stale_timeout_s: 0.3
          watchdog_hz: 50
        """
        from emb_core.base_kinematics import DiffDrive, Mecanum, Omni
        from emb_core.errors import ConfigError

        c = dict(cfg)
        c.pop("type", None)
        c.pop("name", None)
        kin = dict(c.pop("kinematics", None) or {})
        hw_name = kin.pop("from_hardware", None)
        if hw_name:
            # 迭代 v55：轮径 / 轮距 / 轮角取自单一硬件描述（configs/hardware/<名>.yaml），不在驱动配置里重复写
            from emb_core.hardware import HardwareSpec, default_spec_path

            root = getattr(ctx, "config_root", None)
            if root is None:
                raise ConfigError("kinematics.from_hardware 需要 BuildContext.config_root")
            model = HardwareSpec.load(default_spec_path(root, str(hw_name))).base_model()
        else:
            kind = str(kin.pop("type", "diff"))
            models = {"diff": DiffDrive, "mecanum": Mecanum, "omni": Omni}
            if kind not in models:
                raise ConfigError(
                    f"robot.base.kinematics.type：未知 {kind!r}（diff / mecanum / omni）"
                )
            try:
                model = models[kind](
                    **{k: (tuple(v) if isinstance(v, list) else float(v)) for k, v in kin.items()}
                )
            except TypeError as exc:
                raise ConfigError(f"robot.base.kinematics 参数错误：{exc}") from exc
        bus_cfg = dict(c.pop("bus", None) or {})
        iface = str(bus_cfg.get("interface", "socketcan"))
        fields = CanopenBaseConfig.__dataclass_fields__
        unknown = sorted(set(c) - set(fields))
        if unknown:
            raise ConfigError(f"robot.base（canopen）未知字段：{unknown}")
        if "node_ids" in c:
            c["node_ids"] = tuple(int(n) for n in c["node_ids"])
        conf = CanopenBaseConfig(**c)
        bus: CanBus
        if iface == "loopback":
            lb = LoopbackBus()
            for n in conf.node_ids:
                lb.attach(sim_cia402_node(n))
            bus = lb
        else:
            bus = PythonCanBus(
                str(bus_cfg.get("channel", "can0")), iface, int(bus_cfg.get("bitrate", 500000))
            )
        return cls(bus, model, conf)

    def poll(self) -> None:
        """处理总线上的全部待收帧（PDO / 心跳），并积分里程计。"""
        with self.lock:
            got = False
            while True:
                f = self.bus.recv(0.0)
                if f is None:
                    break
                cid = f[0]
                if 0x181 <= cid <= 0x1FF:
                    got = True
                for n in self.nodes:
                    n.dispatch(*f)
            from emb_core.base_kinematics import integrate

            now = self.clock()
            if got:
                self._t_rx = now
            w = [d.velocity_rad_s for d in self.drives]
            v = self.model.forward(w)
            if self._t_odom is not None:
                self._pose = integrate(self._pose, v, max(0.0, now - self._t_odom))
            self._vel, self._t_odom = v, now
            # 故障检测：驱动器进入 fault / 心跳丢失 → 锁存，刹停
            if self._connected and not self.fault:
                bad = [
                    d.node.id for d in self.drives if d.state in ("fault", "fault_reaction_active")
                ]
                dead = [
                    n.id
                    for n in self.nodes
                    if n.last_heartbeat is not None and not n.online(self.cfg.heartbeat_timeout_s)
                ]
                if bad or dead:
                    self.fault = f"驱动器故障 {bad}" if bad else f"节点心跳丢失 {dead}"
                    self._halt()

    def _halt(self) -> None:
        for d in self.drives:
            try:
                d.quick_stop()
            except Exception:
                pass
        self._stopped = True

    def _loop(self) -> None:
        period = 1.0 / max(self.cfg.watchdog_hz, 1.0)
        while self._running.is_set():
            try:
                self.poll()
                self.watchdog()
            except Exception:  # 后台线程不能死：异常时刹停，下一周期继续
                self._halt()
            time.sleep(period)

    def reset_fault(self) -> bool:
        """人工复位：驱动器故障复位 + 重新使能。仍有故障返回 False。"""
        with self.lock:
            self.fault = ""
            t0 = self.clock()
            while self.clock() - t0 < self.cfg.enable_timeout_s:
                self.poll()
                states = [d.step_enable() for d in self.drives]
                if all(s == "operation_enabled" for s in states) and all(
                    d.state == "operation_enabled" for d in self.drives
                ):
                    return not self.fault
                self.sleep(0.01)
            return False

    def connect(self) -> None:
        if self._connected:
            return
        for n in self.nodes:
            n.nmt(NMT_PREOP)
        for d in self.drives:
            d.configure_velocity_mode()
        for n in self.nodes:
            n.nmt(NMT_START)
        t0 = self.clock()
        while True:
            self.poll()
            states = [d.step_enable() for d in self.drives]
            if all(d.state == "operation_enabled" for d in self.drives):
                break
            if self.clock() - t0 > self.cfg.enable_timeout_s:
                raise HardwareError(f"CANopen 驱动器使能超时：{states}")
            self.sleep(0.01)
        self._connected = True
        self._t_cmd = self.clock()
        self._t_rx = self.clock()
        if self.cfg.watchdog_hz > 0:
            self._running.set()
            self._thread = threading.Thread(target=self._loop, name=f"{self.name}-wd", daemon=True)
            self._thread.start()

    def disconnect(self) -> None:
        if not self._connected:
            return
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        for d in self.drives:
            try:
                d.quick_stop()
                d.disable()
            except Exception:
                pass
        for n in self.nodes:
            n.nmt(NMT_STOP)
        self._connected = False

    def disable_torque(self) -> None:
        """停止类别 0 用（`stop_policy.make_stop_manager`）。"""
        for d in self.drives:
            d.disable()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def _require(self) -> None:
        """与 SerialBase 同语义：未连接 / 故障锁存 / 数据过期 → 抛异常（控制循环进入安全状态）。"""
        if not self._connected:
            raise DeviceNotConnectedError("CANopen 底盘未连接")
        if self.fault:
            raise HardwareError(f"CANopen 底盘故障：{self.fault}（人工复位 reset_fault）")
        if self._t_rx is not None and self.clock() - self._t_rx > self.cfg.stale_timeout_s:
            self._halt()
            raise HardwareError(
                f"CANopen 底盘超过 {self.cfg.stale_timeout_s:.2f} s 没有驱动器数据（总线掉线？）"
            )

    def send_velocity(self, cmd: BaseVelocity) -> None:
        with self.lock:
            self.poll()
            self._require()
            from emb_core.base_kinematics import BaseModel

            w = BaseModel.limit(
                self.model.inverse(cmd.vx_m_s, cmd.vy_m_s, cmd.wz_rad_s), self.cfg.max_wheel_rad_s
            )
            for d, x in zip(self.drives, w):
                d.set_velocity(float(x))
            self._t_cmd = self.clock()
            self._stopped = False

    def stop(self) -> None:
        with self.lock:
            for d in self.drives:
                try:
                    d.set_velocity(0.0)
                except HardwareError:
                    d.quick_stop()
            self._stopped = True

    def watchdog(self) -> bool:
        """指令超时则停车（后台线程周期调用；watchdog_hz = 0 时由调用方调用）。返回是否触发。"""
        with self.lock:
            if (
                self._connected
                and not self._stopped
                and self._t_cmd is not None
                and self.clock() - self._t_cmd > self.cfg.cmd_timeout_s
            ):
                self.stop()
                return True
            return False

    def read_state(self) -> BaseState:
        with self.lock:
            self.poll()
            self._require()
            x, y, th = self._pose
            vx, vy, wz = self._vel
        now = self.clock()
        return BaseState(Pose2D(x, y, th), BaseVelocity(vx, vy, wz, now), now)


def sim_cia402_node(
    node_id: int, accept: Callable[[int, int], bool] | None = None
) -> Callable[[int, bytes], list[Frame]]:
    """虚拟 CiA 402 从站（测试用）：响应 SDO、按控制字推进状态字、目标速度即实际速度（TPDO1 回报）。"""
    st: dict[str, int] = {"sw": 0x40, "vel": 0}
    od: dict[tuple[int, int], int] = {}

    def fn(cid: int, data: bytes) -> list[Frame]:
        out: list[Frame] = []
        if cid == 0x600 + node_id:
            cmd, idx, sub = struct.unpack_from("<BHB", data, 0)
            if cmd & 0xE0 == 0x20:  # 下载
                if accept is not None and not accept(idx, sub):
                    return [(0x580 + node_id, struct.pack("<BHBI", 0x80, idx, sub, 0x06090011))]
                od[(idx, sub)] = int(struct.unpack_from("<I", data, 4)[0])
                out.append((0x580 + node_id, struct.pack("<BHB4x", 0x60, idx, sub)))
            elif cmd == 0x40:
                v = st["sw"] if (idx, sub) == (0x6041, 0) else od.get((idx, sub), 0)
                out.append((0x580 + node_id, struct.pack("<BHBI", 0x43, idx, sub, int(v))))
        elif cid == 0x200 + node_id:
            cw, vel = struct.unpack_from("<Hi", data, 0)
            sw = st["sw"]
            if cw == CW_FAULT_RESET:
                sw = 0x40
            elif cw == CW_SHUTDOWN:
                sw = 0x21
            elif cw == CW_SWITCH_ON:
                sw = 0x23
            elif cw == CW_ENABLE and sw in (0x23, 0x27):
                sw = 0x27
            elif cw == CW_DISABLE_VOLTAGE:
                sw = 0x40
            elif cw == CW_QUICK_STOP:
                sw = 0x07
            st["sw"] = sw
            st["vel"] = vel if sw == 0x27 else 0
            out.append((0x180 + node_id, struct.pack("<Hi", sw, int(st["vel"]))))
        elif cid == 0x000 and len(data) >= 2 and data[1] in (0, node_id):
            out.append((0x700 + node_id, bytes([0x05 if data[0] == NMT_START else 0x7F])))
        return out

    return fn
