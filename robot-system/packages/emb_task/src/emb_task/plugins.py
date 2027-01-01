"""注册 emb_task 的组件。"""

from __future__ import annotations

from typing import Any

from emb_core.errors import ConfigError
from emb_core.registry import BuildContext, Registry
from emb_task.catalog import SkillCatalog
from emb_task.llm_planner import LLMPlanner, OpenAICompatibleClient
from emb_task.rule_planner import RuleBasedPlanner


class _LLMPlannerFactory:
    """配置：{type: llm, catalog: <路径>, client: {base_url, model, api_key_env}, max_attempts}"""

    @staticmethod
    def from_config(cfg: dict[str, Any], ctx: BuildContext) -> LLMPlanner:
        params = dict(cfg)
        catalog_path = params.pop("catalog", None)
        client_cfg = params.pop("client", None)
        if not catalog_path or not isinstance(client_cfg, dict):
            raise ConfigError("llm 规划器需要 catalog 路径和 client 配置")
        catalog = SkillCatalog.load(ctx.resolve_path(catalog_path))
        return LLMPlanner(OpenAICompatibleClient(**client_cfg), catalog, **params)


def register(registry: Registry) -> None:
    registry.add("planner", "rules", RuleBasedPlanner)
    registry.add("planner", "llm", _LLMPlannerFactory)
