"""Программная политика доступа компонентов к MCP (лаба 3).

Доступ = пересечение двух списков: что сервер предоставляет сейчас и что разрешено
компоненту. Всё, чего нет в таблице, запрещено. Проверка выполняется перед вызовом.
"""

from enum import StrEnum
from typing import Any

from app.mcp_client import ToolInfo, ToolResult
from app.tracing import span


class Component(StrEnum):
    ROUTER = "router"
    SCHEDULE = "schedule"
    KNOWLEDGE = "knowledge"
    LIFESTYLE = "lifestyle"


TOOL_POLICY: dict[Component, frozenset[str]] = {
    Component.ROUTER: frozenset(),
    Component.SCHEDULE: frozenset({"get_schedule", "add_reminder"}),
    Component.KNOWLEDGE: frozenset({"search_materials"}),
    Component.LIFESTYLE: frozenset({"get_weather"}),
}
RESOURCE_POLICY: dict[Component, frozenset[str]] = {
    Component.ROUTER: frozenset(),
    Component.SCHEDULE: frozenset({"schedule://current-week"}),
    Component.KNOWLEDGE: frozenset({"materials://catalog"}),
    Component.LIFESTYLE: frozenset(),
}
# Требуют подтверждения независимо от того, что сервер написал в readOnlyHint.
MUTATING_TOOLS = frozenset({"add_reminder"})
KNOWN_TOOLS = frozenset().union(*TOOL_POLICY.values())


class PolicyDenied(Exception):
    """Компоненту запрещён инструмент или ресурс."""


class ScopedMcp:
    """MCP-клиент глазами одного компонента: чужие инструменты не видны и не вызываются."""

    def __init__(self, mcp: Any, component: Component, *, read_only: bool = False):
        self._mcp = mcp
        self.component = component
        self._read_only = read_only

    def _allowed(self, tool: ToolInfo) -> bool:
        if tool.name not in TOOL_POLICY[self.component]:
            return False
        return not self._read_only or (tool.read_only and tool.name not in MUTATING_TOOLS)

    @property
    def tools(self) -> list[ToolInfo]:
        # Вычисляется каждый раз: список сервера мог измениться после переподключения.
        return [
            ToolInfo(
                name=tool.name,
                description=tool.description,
                input_schema=tool.input_schema,
                read_only=tool.read_only and tool.name not in MUTATING_TOOLS,
            )
            for tool in self._mcp.tools
            if self._allowed(tool)
        ]

    async def ensure_started(self) -> bool:
        return await self._mcp.ensure_started()

    def _check(self, name: str) -> None:
        if name not in {tool.name for tool in self.tools}:
            raise PolicyDenied(name)

    async def call_tool(
        self, name: str, arguments: dict[str, Any], meta: dict[str, Any] | None = None
    ) -> ToolResult:
        with span(self.component, "call_tool", tool_name=safe_tool_name(name)) as current:
            await self._mcp.ensure_started()
            self._check(name)
            if name in MUTATING_TOOLS:  # только через call_add_reminder после подтверждения
                raise PolicyDenied(name)
            result = await self._mcp.call_tool(name, arguments, meta=meta)
            if result.is_error:
                current.fail("tool_error")
            return result

    async def call_add_reminder(
        self, arguments: dict[str, Any], owner_id: int, key: str, timezone: str
    ) -> ToolResult:
        with span(self.component, "call_tool", tool_name="add_reminder") as current:
            await self._mcp.ensure_started()
            self._check("add_reminder")
            result = await self._mcp.call_add_reminder(arguments, owner_id, key, timezone)
            if result.is_error:
                current.fail("tool_error")
            return result

    async def read_resource(self, uri: str) -> str:
        with span(self.component, "read_resource"):
            await self._mcp.ensure_started()
            if uri not in RESOURCE_POLICY[self.component] or uri not in self._mcp.resources:
                raise PolicyDenied(uri)
            return await self._mcp.read_resource(uri)


def safe_tool_name(name: str) -> str:
    """Имя приходит от модели и может содержать что угодно, поэтому в трассу идут известные."""
    return name if name in KNOWN_TOOLS else "unknown"
