"""大模型规划器：自然语言 → 严格 JSON 计划 → 校验 → 失败反馈重试（ADR-0013）。

LLM 客户端通过依赖注入传入（`LLMClient` 协议：`complete(messages) -> str`），测试中使用假客户端，不访问网络。
内置 `OpenAICompatibleClient`（HTTP，仅标准库），适用于 Qwen / DeepSeek / vLLM 等 OpenAI 兼容接口；
API key **只从环境变量读取**。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from emb_core.errors import ConfigError, PlanningError
from emb_core.interfaces import Plan, PlanStep
from emb_core.log import get_logger
from emb_task.catalog import SkillCatalog, validate_plan

_log = get_logger(__name__)

Message = Mapping[str, str]

SYSTEM_PROMPT = """你是机器人任务规划器。把用户指令拆解为技能序列。
只能使用下列技能，参数必须符合说明：
{catalog}

只输出一个 JSON 对象，不要输出任何其他文字，格式：
{{"steps": [{{"skill": "<技能名>", "args": {{...}}}}]}}
如果指令无法用这些技能完成，输出 {{"steps": [], "reason": "<原因>"}}。"""


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, messages: Sequence[Message]) -> str: ...


def parse_plan_json(text: str, instruction: str) -> Plan:
    """解析模型输出。允许外层包裹 ```json 代码块，其他任何多余内容都视为格式错误。"""
    # 推理模型（Qwen3 等）可能先输出 <think>…</think>：去掉后再按严格 JSON 解析
    s = re.sub(r"^\s*<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.DOTALL)
    if fenced:
        s = fenced.group(1)
    try:
        data = json.loads(s)
    except json.JSONDecodeError as exc:
        raise PlanningError(f"输出不是合法 JSON：{exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        raise PlanningError('输出应为 {"steps": [...]}')
    if not data["steps"]:
        raise PlanningError(f"模型认为无法完成：{data.get('reason', '未给出原因')}")
    steps = []
    for i, raw in enumerate(data["steps"], start=1):
        if not isinstance(raw, dict) or not isinstance(raw.get("skill"), str):
            raise PlanningError(f"第 {i} 步缺少 skill")
        args = raw.get("args", {})
        if not isinstance(args, dict):
            raise PlanningError(f"第 {i} 步 args 应为对象")
        steps.append(PlanStep(skill=raw["skill"], args=args))
    return Plan(instruction=instruction, steps=tuple(steps))


class LLMPlanner:
    """带校验和重试的大模型规划器。"""

    def __init__(
        self,
        client: LLMClient,
        catalog: SkillCatalog,
        max_attempts: int = 3,
        initial_state: Mapping[str, Any] | None = None,
        extra_check: Callable[[Plan], None] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ConfigError("max_attempts 至少为 1")
        self._client = client
        self._catalog = catalog
        # 目录校验之外的计划策略（例如"放到碗里要先到柜台"）；抛 PlanningError 时和目录错误一样反馈给模型重试
        self._extra_check = extra_check
        self._max_attempts = int(max_attempts)
        self._initial_state = dict(initial_state or {})
        self.last_attempts = 0

    def plan(self, instruction: str, context: Mapping[str, Any]) -> Plan:
        state = dict(context.get("state", self._initial_state))
        user = f"指令：{instruction}"
        if context.get("scene"):
            user += f"\n场景信息：{json.dumps(context['scene'], ensure_ascii=False)}"
        if state:
            user += f"\n当前状态：{json.dumps(state, ensure_ascii=False)}"
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(catalog=self._catalog.describe())},
            {"role": "user", "content": user},
        ]
        last_error = ""
        for attempt in range(1, self._max_attempts + 1):
            self.last_attempts = attempt
            reply = self._client.complete(messages)
            try:
                plan = parse_plan_json(reply, instruction)
                validate_plan(plan, self._catalog, state)
                if self._extra_check is not None:
                    self._extra_check(plan)
                return plan
            except PlanningError as exc:
                last_error = str(exc)
                _log.warning(
                    "计划校验失败，重试",
                    extra={"fields": {"attempt": attempt, "error": last_error}},
                )
                messages.append({"role": "assistant", "content": reply})
                messages.append(
                    {
                        "role": "user",
                        "content": f"上一个计划不合法：{last_error}。请修正后只输出 JSON。",
                    }
                )
        raise PlanningError(f"{self._max_attempts} 次尝试后仍未得到合法计划：{last_error}")


class OpenAICompatibleClient:
    """OpenAI 兼容的 Chat Completions 客户端（仅标准库）。

    **需要网络和 API key，默认不在测试中使用。** key 从环境变量 `api_key_env` 读取，不写在配置里。
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "EMB_LLM_API_KEY",
        timeout_s: float = 30.0,
        temperature: float = 0.0,
    ) -> None:
        if not base_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise ConfigError("LLM 接口必须使用 https（本机调试可用 http://127.0.0.1）")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._key_env = api_key_env
        self._timeout = float(timeout_s)
        self._temperature = float(temperature)

    def complete(self, messages: Sequence[Message]) -> str:
        key = os.environ.get(self._key_env)
        if not key:
            raise ConfigError(f"环境变量 {self._key_env} 未设置（API key 不能写在配置文件里）")
        body = json.dumps(
            {"model": self._model, "messages": list(messages), "temperature": self._temperature}
        ).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise PlanningError(f"调用大模型失败：{exc}") from exc
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise PlanningError(f"大模型返回格式异常：{str(data)[:200]}") from exc
