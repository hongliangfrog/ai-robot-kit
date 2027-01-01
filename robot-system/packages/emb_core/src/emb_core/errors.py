"""异常层级。

所有本项目的异常都继承 `EmbError`，调用方可以只捕获这一个基类。
层级说明见 docs/architecture.md 第 6 节。
"""

from __future__ import annotations


class EmbError(Exception):
    """本项目所有异常的基类。"""


class ConfigError(EmbError):
    """配置缺失、类型错误、未标定、可选依赖未安装。"""


class RegistryError(EmbError):
    """组件未注册或重复注册。"""


class ValidationError(EmbError, ValueError):
    """数据形状、名称或数值不合法。"""


class HardwareError(EmbError):
    """设备通信或状态错误。出现时系统必须进入安全状态。"""


class DeviceNotConnectedError(HardwareError):
    """设备尚未连接就被读写。"""


class SafetyViolation(EmbError):
    """安全链拒绝了指令，且调用方要求严格模式。"""


class ProtocolError(EmbError):
    """推理协议错误：帧格式、版本、令牌、大小超限。"""


class PlanningError(EmbError):
    """任务计划无法生成或校验失败。"""
