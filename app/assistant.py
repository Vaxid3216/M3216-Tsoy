"""Логика ассистента без привязки к Telegram: режимы, настройки, история, вызов модели."""

import json

import asyncpg

from app import storage, storage_notifications, storage_traces
from app.config import Settings
from app.llm import LLMClient, LLMError
from app.prompts import MODE_DESCRIPTIONS, PROMPTS, history_note

TELEGRAM_LIMIT = 4096
TEMPERATURES = (0.0, 0.3, 0.7, 1.0)

GENERIC_ERROR = "Что-то пошло не так. Попробуйте ещё раз чуть позже."


class PgStorage:
    """Хранилище на PostgreSQL; в тестах его заменяет объект с теми же методами."""

    def __init__(self, pool: asyncpg.Pool):
        self._pool = pool

    async def get_user(self, user_id: int) -> dict:
        row = await storage.get_or_create_user(self._pool, user_id)
        return {
            "mode": row["mode"],
            "temperature": float(row["temperature"]),
            "timezone": row["timezone"],
            "city": json.loads(row["city"]) if row["city"] else None,
            "briefing_enabled": row["briefing_enabled"],
        }

    async def set_mode(self, user_id: int, mode: str) -> None:
        await storage.set_mode(self._pool, user_id, mode)

    async def set_temperature(self, user_id: int, temperature: float) -> None:
        await storage.set_temperature(self._pool, user_id, temperature)

    async def history(self, user_id: int, limit: int) -> list[dict]:
        rows = await storage.get_history(self._pool, user_id, limit)
        return [
            {
                "role": row["role"],
                "content": row["content"],
                **({"sources": tuple(row["sources"])} if row["sources"] else {}),
            }
            for row in rows
        ]

    async def add_message(
        self, user_id: int, role: str, content: str, sources: tuple[str, ...] = ()
    ) -> None:
        await storage.add_message(self._pool, user_id, role, content, sources)

    async def reset_history(self, user_id: int) -> None:
        await storage.reset_history(self._pool, user_id)

    # ---- лаба 2: агент ----

    async def set_timezone(self, user_id: int, timezone: str) -> None:
        await storage.set_timezone(self._pool, user_id, timezone)

    async def mark_update_processed(self, update_id: int) -> bool:
        return await storage.mark_update_processed(self._pool, update_id)

    async def prepare_action(self, user_id, update_id, tool, args, ttl_seconds):
        return await storage.prepare_action(self._pool, user_id, update_id, tool, args, ttl_seconds)

    async def get_action(self, user_id, action_id):
        return await storage.get_action(self._pool, user_id, action_id)

    async def begin_execution(self, user_id, action_id):
        return await storage.begin_execution(self._pool, user_id, action_id)

    async def finish_action(self, user_id, action_id, success):
        return await storage.finish_action(self._pool, user_id, action_id, success)

    async def cancel_action(self, user_id, action_id):
        return await storage.cancel_action(self._pool, user_id, action_id)

    async def expire_action(self, user_id, action_id):
        return await storage.expire_action(self._pool, user_id, action_id)

    async def add_audit(self, user_id, action, check_status, exec_status, **kwargs):
        await storage.add_audit(self._pool, user_id, action, check_status, exec_status, **kwargs)

    async def last_audit(self, user_id):
        return await storage.last_audit(self._pool, user_id)

    # ---- лаба 3: настройки уведомлений и трассы ----

    async def save_chat(self, user_id: int, chat_id: int) -> None:
        await storage_notifications.save_chat(self._pool, user_id, chat_id)

    async def set_city(self, user_id: int, city: dict) -> None:
        await storage_notifications.set_city(self._pool, user_id, city)

    async def set_briefing(self, user_id: int, enabled: bool) -> None:
        await storage_notifications.set_briefing(self._pool, user_id, enabled)

    async def save_trace(self, trace) -> None:
        await storage_traces.save_trace(self._pool, trace)

    async def get_trace(self, user_id: int, trace_id=None):
        return await storage_traces.get_trace(self._pool, user_id, trace_id)


def plain_history(history: list[dict]) -> list[dict]:
    """Реплики в формате LLM API: служебные поля истории модели не отправляются."""
    return [{"role": item["role"], "content": item["content"]} for item in history]


def trim_history(
    history: list[dict], current: str, max_messages: int, max_chars: int
) -> list[dict]:
    """Оставляет самые новые сообщения в пределах лимитов, сохраняя порядок.

    Объём оценивается числом символов. Текущий запрос в историю не входит, но
    его длина вычитается из бюджета, а история начинается с реплики пользователя.
    """
    budget = max_chars - len(current)
    kept: list[dict] = []
    total = 0
    for message in reversed(history[-max_messages:]):
        total += len(message["content"])
        if total > budget:
            break
        kept.append(message)
    kept.reverse()
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept


def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Режет текст на части не длиннее limit без потери символов."""
    parts = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit) + 1 or text.rfind(" ", 0, limit) + 1 or limit
        parts.append(text[:cut])
        text = text[cut:]
    if text:
        parts.append(text)
    return parts


class Assistant:
    def __init__(self, store: PgStorage, llm: LLMClient, settings: Settings):
        self._store = store
        self._llm = llm
        self._settings = settings

    async def start_text(self, user_id: int) -> str:
        user = await self._store.get_user(user_id)
        modes = "\n".join(f"/{mode} — {text}" for mode, text in MODE_DESCRIPTIONS.items())
        return (
            "Привет! Я AI-ассистент студента. Напишите сообщение, и я отвечу "
            "в выбранном режиме.\n\n"
            f"Режимы:\n{modes}\n\n"
            "Другие команды:\n"
            "/settings — показать настройки или выбрать temperature\n"
            "/reset — очистить историю диалога\n\n"
            "Инструменты (погода, расписание, напоминания):\n"
            "/tools — какие инструменты доступны\n"
            "/timezone — задать часовой пояс, например /timezone Europe/Moscow\n"
            "/why — почему агент принял последнее решение\n"
            "/trace last — этапы обработки последнего запроса\n\n"
            "Уведомления:\n"
            "/city — город для утренней сводки, например /city Казань, Россия\n"
            "/briefing_on — включить ежедневную сводку в 08:00\n"
            "/briefing_off — отключить сводку\n"
            "/notifications — текущие настройки уведомлений\n\n"
            "Можно писать обычным языком: «Какая погода в Казани?», "
            "«Напомни завтра в 18:30 отправить отчёт», "
            "«Объясни по материалам, что такое MCP».\n\n"
            f"Сейчас включён режим: {user['mode']}."
        )

    async def switch_mode(self, user_id: int, mode: str) -> str:
        await self._store.get_user(user_id)
        await self._store.set_mode(user_id, mode)
        return (
            f"Режим переключён: /{mode} — {MODE_DESCRIPTIONS[mode]}. "
            "История предыдущего режима очищена."
        )

    async def show_settings(self, user_id: int) -> str:
        user = await self._store.get_user(user_id)
        return (
            f"Режим: {user['mode']}\n"
            f"Модель: {self._settings.llm_model}\n"
            f"Temperature: {user['temperature']:.1f}\n\n"
            "Чтобы изменить temperature, отправьте, например, /settings 0.7. "
            f"Допустимые значения: {', '.join(f'{t:.1f}' for t in TEMPERATURES)}."
        )

    async def set_temperature(self, user_id: int, raw: str) -> str:
        try:
            value = float(raw.strip().replace(",", "."))
        except ValueError:
            value = None
        if value not in TEMPERATURES:
            allowed = ", ".join(f"{t:.1f}" for t in TEMPERATURES)
            return f"Такое значение не подходит. Допустимые значения temperature: {allowed}."
        await self._store.get_user(user_id)
        await self._store.set_temperature(user_id, value)
        return f"Temperature: {value:.1f}. Новое значение применится со следующего запроса."

    async def reset(self, user_id: int) -> str:
        await self._store.reset_history(user_id)
        return "История диалога очищена. Режим и temperature сохранены."

    async def answer(self, user_id: int, text: str) -> list[str]:
        """Возвращает части ответа; при сбое модели одно безопасное сообщение."""
        settings = self._settings
        user = await self._store.get_user(user_id)
        history = trim_history(
            await self._store.history(user_id, settings.history_max_messages),
            text,
            settings.history_max_messages,
            settings.history_max_chars,
        )
        prompt = PROMPTS.get(user["mode"], PROMPTS["study"])
        messages = [
            {"role": "system", "content": prompt + history_note(history)},
            *plain_history(history),
            {"role": "user", "content": text},
        ]
        # Вопрос сохраняется до вызова модели: при сбое он останется в контексте,
        # и при следующем сообщении модель увидит его. Историю читаем выше, до этой
        # записи, поэтому текущий вопрос не попадёт в запрос дважды.
        await self._store.add_message(user_id, "user", text)
        try:
            reply = (await self._llm.complete(messages, user["temperature"])).strip()
        except LLMError as exc:
            return [str(exc)]
        await self._store.add_message(user_id, "assistant", reply)
        return split_message(reply)
