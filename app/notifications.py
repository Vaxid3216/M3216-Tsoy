"""Проактивные сообщения: доставка напоминаний и ежедневная сводка (лаба 3).

Очередь и состояния лежат в PostgreSQL, поэтому после перезапуска работа продолжается.
Модель здесь не вызывается: тексты и получателя определяет приложение.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import asyncpg

from app import storage_notifications as repo
from app import storage_traces
from app.agent.contracts import AgentResult, KnowledgeFacts, ScheduleFacts, WeatherFacts
from app.agent.specialists import city_label
from app.assistant import TELEGRAM_LIMIT
from app.tracing import Tracer, span

logger = logging.getLogger("app.notifications")

POLL_SECONDS = 10
BRIEFING_TIME = time(8, 0)
BRIEFING_GRACE = timedelta(minutes=60)
SECTION_TIMEOUT = 20
LATE_AFTER = timedelta(minutes=1)
RETRY_DELAYS = (timedelta(seconds=30), timedelta(minutes=2))
LEASE = timedelta(minutes=3)  # больше, чем сборка сводки плюс отправка
MAX_JOBS_PER_RUN = 50
TRACE_RETENTION = timedelta(days=14)


class TemporaryDeliveryError(Exception):
    """Стоит повторить позже."""

    def __init__(self, code: str, retry_after: float = 0):
        super().__init__(code)
        self.code = code
        self.retry_after = retry_after


class PermanentDeliveryError(Exception):
    """Повтор не поможет, например пользователь заблокировал бота."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


Send = Callable[[int, str], Awaitable[None]]


class PgNotifications:
    """Очередь уведомлений в PostgreSQL; в тестах заменяется объектом с теми же методами."""

    def __init__(self, pool: asyncpg.Pool):
        self._pool = pool

    async def enqueue_due_reminders(self, now):
        return await repo.enqueue_due_reminders(self._pool, now)

    async def briefing_subscribers(self):
        return await repo.briefing_subscribers(self._pool)

    async def enqueue_briefing(self, *args):
        return await repo.enqueue_briefing(self._pool, *args)

    async def close_expired(self, now):
        await repo.close_expired(self._pool, now)

    async def claim(self, now, lease):
        return await repo.claim(self._pool, now, lease)

    async def save_body(self, job, body):
        await repo.save_body(self._pool, job, body)

    async def retry_later(self, job, at, error_code):
        await repo.retry_later(self._pool, job, at, error_code)

    async def finish(self, job, status, now, error_code=None):
        return await repo.finish(self._pool, job, status, now, error_code)

    async def reminders_between(self, user_id, start, end):
        return await repo.reminders_between(self._pool, user_id, start, end)

    async def delete_old_traces(self, before):
        await storage_traces.delete_old_traces(self._pool, before)


class BriefingService:
    """Собирает сводку из независимых разделов; отказ одного не отменяет остальные."""

    def __init__(self, supervisor: Any, queue: Any, timeout: float = SECTION_TIMEOUT):
        self._supervisor = supervisor
        self._queue = queue
        self._timeout = timeout

    async def build(self, user_id: int, user: dict) -> str:
        zone = ZoneInfo(user["timezone"])
        request = self._supervisor.build_request(
            user_id, user["timezone"], "Ежедневная сводка", "daily_briefing"
        )
        local = request.local_time
        start = datetime.combine(local.date(), time.min, zone)
        end = datetime.combine(local.date() + timedelta(days=1), time.min, zone)
        lessons, weather, focus, reminders = await asyncio.gather(
            self._limited(self._supervisor.schedule.day(request)),
            self._limited(self._supervisor.lifestyle.current(request, user["city"])),
            self._limited(self._supervisor.knowledge.focus(request)),
            self._limited(self._queue.reminders_between(user_id, start, end)),
        )
        text = "\n\n".join(
            [
                f"Сводка на {local:%d.%m.%Y}",
                "Занятия:\n" + _lessons(lessons),
                "Напоминания:\n" + _reminders(reminders, zone),
                f"Погода ({city_label(user['city'])}):\n" + _weather(weather),
                "Учебный фокус:\n" + _focus(focus),
                f"Подготовлено в {local:%H:%M}, часовой пояс {user['timezone']}.",
            ]
        )
        return text if len(text) <= TELEGRAM_LIMIT else text[: TELEGRAM_LIMIT - 1] + "…"

    async def _limited(self, work: Awaitable[Any]) -> Any:
        """Результат раздела или строка с причиной, почему его нет."""
        try:
            return await asyncio.wait_for(work, self._timeout)
        except TimeoutError:
            return "данных нет: источник не ответил вовремя."
        except Exception as exc:
            logger.warning("Раздел сводки не собран: %s.", type(exc).__name__)
            return "данных нет: источник сейчас недоступен."


def _lessons(result: AgentResult | str) -> str:
    if isinstance(result, str):
        return result
    if not isinstance(result.facts, ScheduleFacts):
        return "данных нет: расписание сейчас недоступно."
    lessons = [lesson for day in result.facts.days for lesson in day.lessons]
    if not lessons:
        return "занятий сегодня нет."
    return "\n".join(f"{x.start}–{x.end} {x.title}, {x.location}" for x in lessons)


def _reminders(rows: list[dict] | str, zone: ZoneInfo) -> str:
    if isinstance(rows, str):
        return rows
    if not rows:
        return "на сегодня нет."
    return "\n".join(
        f"{row['remind_at'].astimezone(zone):%H:%M} {row['text'][:200]}" for row in rows
    )


def _weather(result: AgentResult | str) -> str:
    if isinstance(result, str):
        return result
    facts = result.facts
    if not isinstance(facts, WeatherFacts):
        return "данных нет: погодный сервис сейчас недоступен."
    wind = f"ветер {facts.wind_speed:g} {facts.wind_unit}"
    return f"{facts.temperature_c:g} °C, {facts.conditions}, {wind}."


def _focus(result: AgentResult | str) -> str:
    if isinstance(result, str):
        return result
    if result.status == "not_found":
        return "подходящих материалов нет."
    if not isinstance(result.facts, KnowledgeFacts):
        return "данных нет: материалы сейчас недоступны."
    source = result.facts.sources[0]
    return f"{result.message} Источник: [{source.document_id}] {source.title}"


class NotificationWorker:
    """Периодически проверяет, что пора отправить, и доводит каждое задание до итога."""

    def __init__(
        self,
        queue: Any,
        store: Any,
        briefing: BriefingService,
        send: Send,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        self._queue = queue
        self._store = store
        self._briefing = briefing
        self._send = send
        self._clock = clock
        self._tracer = Tracer(store)
        self._cleaned_at: datetime | None = None

    async def run_forever(self) -> None:
        while True:
            try:
                await self.run_once()
            except Exception as exc:
                logger.warning("Фоновая обработка: %s, повтор позже.", type(exc).__name__)
            await asyncio.sleep(POLL_SECONDS)

    async def run_once(self) -> None:
        now = self._clock()
        await self._queue.enqueue_due_reminders(now)
        await self._enqueue_briefings(now)
        await self._queue.close_expired(now)
        for _ in range(MAX_JOBS_PER_RUN):
            job = await self._queue.claim(self._clock(), LEASE)
            if job is None:
                break
            async with self._tracer.trace(job["user_id"], job["kind"]):
                await self._deliver(job)
        if self._cleaned_at is None or now - self._cleaned_at > timedelta(hours=1):
            self._cleaned_at = now
            await self._queue.delete_old_traces(now - TRACE_RETENTION)

    async def _enqueue_briefings(self, now: datetime) -> None:
        for user in await self._queue.briefing_subscribers():
            zone = ZoneInfo(user["timezone"])
            today = now.astimezone(zone).date()
            # Пропущенные дни не накапливаются: рассматривается только сегодняшняя дата.
            planned = datetime.combine(today, BRIEFING_TIME, zone).astimezone(UTC)
            if planned <= now <= planned + BRIEFING_GRACE:
                await self._queue.enqueue_briefing(
                    user["user_id"],
                    user["chat_id"],
                    today,
                    planned,
                    planned + BRIEFING_GRACE,
                    now,
                )

    async def _deliver(self, job: dict) -> None:
        if job["kind"] == "daily_briefing":
            text = await self._briefing_text(job)
            if text is None:
                return
        else:
            text = f"Напоминание: {job['body']}"
            if self._clock() - job["scheduled_at"] > LATE_AFTER:
                text += "\n(доставлено с задержкой)"
        if self._clock() > job["deadline_at"]:
            await self._queue.finish(job, "missed", self._clock(), "deadline")
            return
        with span("telegram", "send_message") as current:
            try:
                await self._send(job["chat_id"], text)
            except TemporaryDeliveryError as exc:
                current.fail(exc.code)
                await self._retry(job, exc)
                return
            except PermanentDeliveryError as exc:
                current.fail(exc.code)
                await self._queue.finish(job, "failed", self._clock(), exc.code)
                return
        await self._queue.finish(job, "sent", self._clock())

    async def _briefing_text(self, job: dict) -> str | None:
        """Текст сводки или None, если согласие отозвано."""
        user = await self._store.get_user(job["user_id"])
        if not self._consented(user):
            await self._queue.finish(job, "cancelled", self._clock(), "no_consent")
            return None
        text = job["body"]
        if text is None:
            text = await self._briefing.build(job["user_id"], user)
            await self._queue.save_body(job, text)
            # Сборка занимает секунды: за это время сводку могли отключить.
            if not self._consented(await self._store.get_user(job["user_id"])):
                await self._queue.finish(job, "cancelled", self._clock(), "no_consent")
                return None
        return text

    @staticmethod
    def _consented(user: dict) -> bool:
        return bool(user.get("briefing_enabled") and user.get("timezone") and user.get("city"))

    async def _retry(self, job: dict, error: TemporaryDeliveryError) -> None:
        if job["attempts"] > len(RETRY_DELAYS):
            await self._queue.finish(job, "failed", self._clock(), error.code)
            return
        delay = max(RETRY_DELAYS[job["attempts"] - 1], timedelta(seconds=error.retry_after))
        await self._queue.retry_later(job, self._clock() + delay, error.code)
