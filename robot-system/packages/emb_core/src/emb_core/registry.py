"""组件注册表。

各包在自己的 `plugins.py` 中提供 `register(registry)` 函数注册实现。
有可选重依赖的实现用 `add_lazy` 注册，只有被配置选中时才 import。

    reg = Registry.default()            # 加载 DEFAULT_PLUGINS + 入口点 emb.plugins
    arm = reg.create("arm", {"type": "sim_arm", "num_joints": 3}, ctx)

构造规则：
- 配置字典中 `type` 选择实现，其余键作为关键字参数传给构造函数；
- 如果实现类定义了 `from_config(cfg, ctx)`，改为调用它（用于创建子组件）。
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from emb_core.clock import Clock, MonotonicClock
from emb_core.errors import ConfigError, RegistryError

Factory = Callable[..., Any]

# 默认加载的插件模块（每个模块提供 register(registry)）。缺失的模块会被跳过。
DEFAULT_PLUGINS: tuple[str, ...] = (
    "emb_hal.plugins",
    "emb_safety.plugins",
    "emb_policies.plugins",
    "emb_skills.plugins",
    "emb_task.plugins",
    "emb_eval.plugins",
    "emb_mapping.plugins",
)


@dataclass
class BuildContext:
    """组件构造时可用的上下文。"""

    registry: Registry
    clock: Clock = field(default_factory=MonotonicClock)
    config_root: Path | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def resolve_path(self, path: str | Path) -> Path:
        """相对路径按 config_root 解析。"""
        p = Path(path).expanduser()
        if p.is_absolute() or self.config_root is None:
            return p
        return self.config_root / p


@dataclass(frozen=True)
class _Lazy:
    target: str  # "package.module:ClassName"

    def load(self) -> Factory:
        module_name, _, attr = self.target.partition(":")
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ConfigError(
                f"组件 {self.target} 需要的依赖未安装：{exc}。请按包 README 安装对应 extra"
            ) from exc
        try:
            factory = getattr(module, attr)
        except AttributeError as exc:
            raise RegistryError(f"模块 {module_name} 中没有 {attr}") from exc
        if not callable(factory):
            raise RegistryError(f"{self.target} 不可调用")
        return factory  # type: ignore[no-any-return]


class Registry:
    """按"类别 / 名称"管理组件工厂。"""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Factory | _Lazy]] = {}

    # ---------------------------------------------------------------- 注册

    def add(self, kind: str, name: str, factory: Factory, *, replace: bool = False) -> None:
        self._put(kind, name, factory, replace)

    def add_lazy(self, kind: str, name: str, target: str, *, replace: bool = False) -> None:
        if ":" not in target:
            raise RegistryError(f"延迟注册目标应为 'module:attr' 形式：{target}")
        self._put(kind, name, _Lazy(target), replace)

    def _put(self, kind: str, name: str, entry: Factory | _Lazy, replace: bool) -> None:
        bucket = self._entries.setdefault(kind, {})
        if name in bucket and not replace:
            raise RegistryError(f"{kind}/{name} 已注册")
        bucket[name] = entry

    # ---------------------------------------------------------------- 查询

    def kinds(self) -> list[str]:
        return sorted(self._entries)

    def names(self, kind: str) -> list[str]:
        return sorted(self._entries.get(kind, {}))

    def has(self, kind: str, name: str) -> bool:
        return name in self._entries.get(kind, {})

    def get(self, kind: str, name: str) -> Factory:
        try:
            entry = self._entries[kind][name]
        except KeyError as exc:
            known = ", ".join(self.names(kind)) or "（无）"
            raise RegistryError(f"未注册的组件 {kind}/{name}；已注册：{known}") from exc
        if isinstance(entry, _Lazy):
            factory = entry.load()
            self._entries[kind][name] = factory
            return factory
        return entry

    # ---------------------------------------------------------------- 构造

    def create(self, kind: str, cfg: Mapping[str, Any], ctx: BuildContext | None = None) -> Any:
        """按配置创建组件。"""
        if not isinstance(cfg, Mapping):
            raise ConfigError(f"{kind} 的配置应为字典，实际 {type(cfg).__name__}")
        if "type" not in cfg:
            raise ConfigError(f"{kind} 的配置缺少 type 字段：{dict(cfg)}")
        name = str(cfg["type"])
        factory = self.get(kind, name)
        context = ctx if ctx is not None else BuildContext(registry=self)
        params = {k: v for k, v in cfg.items() if k != "type"}
        from_config = getattr(factory, "from_config", None)
        try:
            if callable(from_config):
                return from_config(params, context)
            return factory(**params)
        except TypeError as exc:
            raise ConfigError(f"创建 {kind}/{name} 失败，配置参数不匹配：{exc}") from exc

    # ---------------------------------------------------------------- 插件

    def load_plugins(self, modules: Iterable[str], *, skip_missing: bool = True) -> list[str]:
        """导入插件模块并调用其 register(registry)。返回成功加载的模块名。"""
        loaded: list[str] = []
        for module_name in modules:
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError as exc:
                if skip_missing and exc.name is not None and module_name.startswith(exc.name):
                    continue
                raise
            register = getattr(module, "register", None)
            if not callable(register):
                raise RegistryError(f"插件模块 {module_name} 没有 register(registry) 函数")
            register(self)
            loaded.append(module_name)
        return loaded

    def load_entry_points(self, group: str = "emb.plugins") -> list[str]:
        """加载通过 Python 入口点注册的第三方插件。"""
        from importlib.metadata import entry_points

        loaded: list[str] = []
        for ep in entry_points().select(group=group):
            ep.load()(self)
            loaded.append(ep.name)
        return loaded

    @classmethod
    def default(cls) -> Registry:
        """加载本项目全部插件和入口点插件。"""
        reg = cls()
        reg.load_plugins(DEFAULT_PLUGINS)
        reg.load_entry_points()
        return reg
