"""Router: только выбирает исполнителя. Инструментов и ресурсов MCP у него нет."""

import json
from typing import Any

from pydantic import ValidationError

from app.agent.contracts import RouteDecision
from app.agent.prompts import ROUTER_PROMPT
from app.tracing import span

HISTORY_LIMIT = 4
HISTORY_CHARS = 300
TEMPERATURE = 0.0

ROUTE_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "route",
        "description": "Сообщить выбранного исполнителя запроса.",
        "parameters": RouteDecision.model_json_schema(),
    },
}


class RouteError(ValueError):
    """Решение Router не прошло проверку по схеме."""


def parse_route(message: dict[str, Any]) -> RouteDecision:
    """Проверяет решение по контракту; неизвестная цель и лишние поля отклоняются."""
    try:
        calls = message.get("tool_calls") or []
        if calls:
            function = calls[0]["function"]
            if function["name"] != "route":
                raise RouteError("вызвана неизвестная функция")
            raw = function["arguments"]
        else:
            raw = message.get("content") or ""
        data = json.loads(raw) if isinstance(raw, str) else raw
        return RouteDecision.model_validate(data)
    except (KeyError, TypeError, IndexError, json.JSONDecodeError, ValidationError):
        raise RouteError("решение не соответствует схеме") from None


class Router:
    def __init__(self, llm: Any):
        self._llm = llm

    async def decide(self, text: str, history: list[dict]) -> RouteDecision:
        """Бросает LLMError при сбое модели и RouteError при негодном решении."""
        recent = [
            {"role": item["role"], "content": item["content"][:HISTORY_CHARS]}
            for item in history[-HISTORY_LIMIT:]
        ]
        messages = [
            {"role": "system", "content": ROUTER_PROMPT},
            *recent,
            {"role": "user", "content": text},
        ]
        with span("router", "decide"):
            return parse_route(await self._llm.chat(messages, TEMPERATURE, [ROUTE_SPEC]))
