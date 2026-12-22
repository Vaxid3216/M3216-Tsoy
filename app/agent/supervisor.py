"""Supervisor: проверяет маршрут, вызывает одного специалиста, отвечает за команды.

`/translate` идёт сразу в прежний обработчик. В `/study` и `/joke` сначала работает
Router; обычные вопросы (`general`) попадают в тот же прежний обработчик режима.
"""

import logging
import re
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from app.agent.contracts import AgentRequest
from app.agent.policy import TOOL_POLICY, Component
from app.agent.router import RouteError, Router
from app.agent.service import STALE_ACTION, AgentReply, _utc_now
from app.agent.specialists import (
    KnowledgeAgent,
    LifestyleAgent,
    ScheduleAgent,
    Specialist,
    city_label,
)
from app.assistant import Assistant, split_message, trim_history
from app.city import CityOffer, CityService
from app.config import Settings
from app.llm import LLMError
from app.tracing import Trace, Tracer, current_trace, render_trace

logger = logging.getLogger("app.agent")

MIN_CONFIDENCE = 0.5
DIRECT_MODES = frozenset({"translate"})
# Материалы выбираются, только если пользователь сам о них сказал: иначе обычный учебный
# вопрос получил бы ответ «в материалах этого нет» вместо объяснения.
ABOUT_MATERIALS = re.compile(r"материал|конспект|документ|лекци|источник", re.I)
CLARIFY = (
    "Уточните, пожалуйста, что нужно: занятия или напоминание, ответ по учебным материалам, "
    "погода или объяснение темы?"
)


class Supervisor:
    def __init__(
        self,
        store: Any,
        llm: Any,
        mcp: Any,
        settings: Settings,
        city: CityService,
        clock: Callable[[], datetime] = _utc_now,
    ):
        self._store = store
        self._settings = settings
        self._clock = clock
        self._assistant = Assistant(store, llm, settings)
        self._router = Router(llm)
        self._city = city
        self._tracer = Tracer(store)
        self.schedule = ScheduleAgent(store, llm, mcp, settings, clock=clock)
        self.knowledge = KnowledgeAgent(store, llm, mcp, settings, clock=clock)
        self.lifestyle = LifestyleAgent(store, llm, mcp, settings, clock=clock)
        self._mcp = mcp
        self._targets: dict[str, Specialist] = {
            "schedule": self.schedule,
            "knowledge": self.knowledge,
            "lifestyle": self.lifestyle,
        }

    def trace(self, user_id: int, operation: str) -> AbstractAsyncContextManager[Trace]:
        return self._tracer.trace(user_id, operation)

    async def remember_chat(self, user_id: int, chat_id: int) -> None:
        """Адрес доставки берётся только из update личного чата."""
        await self._store.save_chat(user_id, chat_id)

    async def handle(self, user_id: int, update_id: int, text: str) -> AgentReply:
        user = await self._store.get_user(user_id)
        if user["mode"] in DIRECT_MODES:
            return await self._general(user_id, text)
        limits = self._settings
        history = trim_history(
            await self._store.history(user_id, limits.history_max_messages),
            text,
            limits.history_max_messages,
            limits.history_max_chars,
        )
        target = "clarify"
        try:
            decision = await self._router.decide(text, history)
            logger.info("Router: %s, уверенность %.2f.", decision.target, decision.confidence)
            # Низкая уверенность только сужает выбор до уточнения и никаких прав не даёт.
            if decision.confidence >= MIN_CONFIDENCE:
                target = decision.target
            if target == "knowledge" and not ABOUT_MATERIALS.search(text):
                target = "general"
        except RouteError as exc:
            logger.warning("Router: %s.", exc)
        except LLMError as exc:
            await self._store.add_message(user_id, "user", text)
            return AgentReply([str(exc)], status="failed", error_code="llm_error")
        if target == "general":
            return await self._general(user_id, text)
        await self._store.add_message(user_id, "user", text)
        specialist = self._targets.get(target)
        if specialist is None:
            await self._store.add_audit(
                user_id, "clarify", "not_applicable", "not_executed", reason="маршрут не определён"
            )
            reply = AgentReply([CLARIFY], status="needs_clarification")
        else:
            reply = await self._delegate(specialist, user_id, update_id, user, text, history)
        await self._store.add_message(user_id, "assistant", "\n".join(reply.parts), reply.sources)
        return reply

    async def _delegate(
        self,
        specialist: Specialist,
        user_id: int,
        update_id: int,
        user: dict,
        text: str,
        history: list[dict],
    ) -> AgentReply:
        request = self.build_request(user_id, user.get("timezone"), text, "user_query")
        result, reply = await specialist.run(request, user, update_id, history)
        if not set(result.used_tools) <= TOOL_POLICY[specialist.component]:
            raise RuntimeError("Специалист сообщил о чужом инструменте.")
        # Текст берётся из проверенного результата (в нём, например, добавлены источники).
        return self._assistant_reply(result.message, reply)

    @staticmethod
    def _assistant_reply(message: str, reply: AgentReply) -> AgentReply:
        return AgentReply(
            split_message(message),
            reply.confirmation,
            reply.status,
            reply.error_code,
            reply.used_tools,
            reply.results,
            reply.sources,
        )

    def build_request(
        self, user_id: int, timezone: str | None, text: str, intent: str
    ) -> AgentRequest:
        """Идентификаторы, время и зону задаёт приложение, а не текст пользователя."""
        trace = current_trace()
        return AgentRequest(
            request_id=trace.request_id if trace else uuid4(),
            trace_id=trace.trace_id if trace else uuid4(),
            actor_id=user_id,
            text=text,
            intent=intent,
            occurred_at=self._clock(),
            timezone=timezone or self._settings.schedule_timezone,
        )

    async def _general(self, user_id: int, text: str) -> AgentReply:
        parts = await self._assistant.answer(user_id, text)
        await self._store.add_audit(user_id, "respond", "not_applicable", "not_executed")
        return AgentReply(parts)

    # ---- подтверждения ----

    async def confirm(self, user_id: int, action_id: str) -> str:
        action = await self._find_action(user_id, action_id)
        allowed = action is not None and action["tool"] in TOOL_POLICY[Component.SCHEDULE]
        return await self.schedule.confirm(user_id, action_id) if allowed else STALE_ACTION

    async def confirm_city(self, user_id: int, action_id: str, index: int) -> str:
        if await self._find_action(user_id, action_id) is None:
            return STALE_ACTION
        return await self._city.confirm(user_id, UUID(action_id), index)

    async def cancel(self, user_id: int, action_id: str) -> str:
        action = await self._find_action(user_id, action_id)
        if action is None or not await self._store.cancel_action(user_id, UUID(action_id)):
            return STALE_ACTION
        if action["tool"] == "set_city":
            return "Хорошо, город не изменён."
        return "Хорошо, напоминание не создано."

    async def _find_action(self, user_id: int, action_id: str) -> dict | None:
        try:
            return await self._store.get_action(user_id, UUID(action_id))
        except ValueError:
            return None

    # ---- команды ----

    async def tools_text(self) -> str:
        # Показывается весь список сервера, а не права отдельного специалиста.
        return await self.schedule.tools_text(self._mcp)

    async def why_text(self, user_id: int) -> str:
        return await self.schedule.why_text(user_id)

    async def timezone_text(self, user_id: int, raw: str | None) -> str:
        return await self.schedule.timezone_text(user_id, raw)

    async def city_offer(self, user_id: int, update_id: int, raw: str | None) -> CityOffer:
        return await self._city.offer(user_id, update_id, raw)

    async def briefing_text(self, user_id: int, enabled: bool) -> str:
        user = await self._store.get_user(user_id)
        if not enabled:
            await self._store.set_briefing(user_id, False)
            return "Ежедневная сводка отключена."
        if not user.get("timezone"):
            return "Сначала задайте часовой пояс: /timezone Europe/Moscow"
        if not user.get("city"):
            return "Сначала выберите город: /city Казань, Россия"
        await self._store.set_briefing(user_id, True)
        return (
            f"Сводка включена: каждый день в 08:00 ({user['timezone']}), "
            f"погода для города {city_label(user['city'])}. Отключить: /briefing_off"
        )

    async def notifications_text(self, user_id: int) -> str:
        user = await self._store.get_user(user_id)
        city = city_label(user["city"]) if user.get("city") else "не выбран"
        state = "включена, 08:00" if user.get("briefing_enabled") else "отключена"
        return (
            f"Город: {city}\n"
            f"Часовой пояс: {user.get('timezone') or 'не задан'}\n"
            f"Ежедневная сводка: {state}"
        )

    async def trace_text(self, user_id: int, raw: str | None) -> str:
        wanted = (raw or "last").strip()
        trace_id = None
        if wanted != "last":
            try:
                trace_id = UUID(wanted)
            except ValueError:
                return "Формат: /trace last или /trace <идентификатор>."
        row = await self._store.get_trace(user_id, trace_id)
        return render_trace(row) if row else "Трасса не найдена."
