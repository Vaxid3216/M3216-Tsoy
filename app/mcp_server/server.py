"""Сборка MCP-сервера: схемы, обработчики и проверка аргументов."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.lowlevel.helper_types import ReadResourceContents
from pydantic import AnyUrl, BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.mcp_server import materials, owner, reminders, schedule, weather

logger = logging.getLogger("app.mcp_server")

WEEK_URI = "schedule://current-week"
CATALOG_URI = "materials://catalog"
MAX_TEXT = 500

CreateReminder = Callable[[int, str, datetime, str, str], Awaitable[tuple[int, bool]]]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class WeatherIn(_Strict):
    city: str = Field(min_length=1, max_length=100, description="Город, можно «Город, Страна».")


class Candidate(_Strict):
    name: str
    country: str
    admin1: str


class WeatherOut(_Strict):
    status: Literal["ok", "ambiguous", "not_found", "error"]
    place: str | None = None
    country: str | None = None
    temperature_c: float | None = None
    conditions: str | None = None
    wind_speed: float | None = None
    wind_unit: str | None = None
    observed_at: str | None = None
    timezone: str | None = None
    candidates: list[Candidate] | None = None
    reason: Literal["timeout", "unavailable", "bad_response"] | None = None


class ScheduleIn(_Strict):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", description="Дата YYYY-MM-DD.")

    @field_validator("date")
    @classmethod
    def _real_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


class LessonOut(_Strict):
    start: str
    end: str
    title: str
    location: str


class ScheduleOut(_Strict):
    date: str
    lessons: list[LessonOut]


class ReminderIn(_Strict):
    text: str = Field(min_length=1, max_length=MAX_TEXT, description="Текст напоминания.")
    remind_at: datetime = Field(description="Время ISO 8601, только будущее.")


class ReminderOut(_Strict):
    reminder_id: int
    remind_at: str
    timezone: str
    created: bool


class MaterialsIn(_Strict):
    query: str = Field(min_length=1, max_length=200, description="Что искать, ключевые слова.")
    limit: int = Field(default=5, ge=1, le=5, description="Сколько фрагментов вернуть.")


class MaterialHit(_Strict):
    document_id: str
    title: str
    fragment: str


class MaterialsOut(_Strict):
    results: list[MaterialHit]


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class Dependencies:
    schedule_file: Path
    schedule_timezone: str
    owner_secret: str
    fetch_json: weather.FetchJson
    create_reminder: CreateReminder
    clock: Callable[[], datetime] = field(default=_utc_now)
    materials_dir: Path = Path("data/materials")


TOOLS = [
    types.Tool(
        name="get_weather",
        description="Текущая погода в городе (температура, ветер, условия). Только чтение.",
        inputSchema=WeatherIn.model_json_schema(),
        outputSchema=WeatherOut.model_json_schema(),
        annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    ),
    types.Tool(
        name="get_schedule",
        description="Занятия на выбранную дату (YYYY-MM-DD). Только чтение.",
        inputSchema=ScheduleIn.model_json_schema(),
        outputSchema=ScheduleOut.model_json_schema(),
        annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    ),
    types.Tool(
        name="search_materials",
        description=(
            "Поиск фрагментов в учебных материалах (конспектах) по ключевым словам. "
            "Возвращает идентификатор документа, название и фрагмент. Только чтение."
        ),
        inputSchema=MaterialsIn.model_json_schema(),
        outputSchema=MaterialsOut.model_json_schema(),
        annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    ),
    types.Tool(
        name="add_reminder",
        description=(
            "Создать напоминание на будущее время. Меняет данные: вызывается "
            "только после подтверждения пользователя."
        ),
        inputSchema=ReminderIn.model_json_schema(),
        outputSchema=ReminderOut.model_json_schema(),
        annotations=types.ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
    ),
]


def _clean(data: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if value is not None}


def build_server(deps: Dependencies) -> Server:
    server: Server = Server("lab2-assistant-tools")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return TOOLS

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "get_weather":
                args = WeatherIn.model_validate(arguments)
                place = _trusted_place(server)
                if place:
                    result = await weather.forecast_at(place, deps.fetch_json)
                else:
                    result = await weather.get_weather(args.city, deps.fetch_json)
                return _clean(WeatherOut.model_validate(result).model_dump())
            if name == "get_schedule":
                day = ScheduleIn.model_validate(arguments)
                lessons = schedule.lessons_on(deps.schedule_file, date.fromisoformat(day.date))
                return {"date": day.date, "lessons": lessons}
            if name == "search_materials":
                wanted = MaterialsIn.model_validate(arguments)
                found = await asyncio.to_thread(
                    materials.search, deps.materials_dir, wanted.query, wanted.limit
                )
                return {"results": found}
            if name == "add_reminder":
                return await _add_reminder(deps, server, arguments)
        except ValidationError as exc:
            raise ValueError(f"Неверные аргументы: {exc.error_count()} ошибок проверки.") from None
        except (schedule.ScheduleError, materials.MaterialsError) as exc:
            raise ValueError(str(exc)) from None
        raise ValueError(f"Неизвестный инструмент: {name}")

    @server.list_resources()
    async def list_resources() -> list[types.Resource]:
        return [
            types.Resource(
                uri=AnyUrl(WEEK_URI),
                name="Расписание на текущую неделю",
                description="Занятия с понедельника по воскресенье, сгруппированы по датам.",
                mimeType="application/json",
            ),
            types.Resource(
                uri=AnyUrl(CATALOG_URI),
                name="Каталог учебных материалов",
                description="Идентификаторы, названия и краткое содержание документов.",
                mimeType="application/json",
            ),
        ]

    @server.read_resource()
    async def read_resource(uri: AnyUrl) -> list[ReadResourceContents]:
        try:
            if str(uri) == WEEK_URI:
                data = {
                    "days": schedule.current_week(
                        deps.schedule_file, deps.clock, deps.schedule_timezone
                    )
                }
            elif str(uri) == CATALOG_URI:
                data = {"documents": materials.catalog(deps.materials_dir)}
            else:
                raise ValueError("Неизвестный ресурс.")
        except (schedule.ScheduleError, materials.MaterialsError) as exc:
            raise ValueError(str(exc)) from None
        body = json.dumps(data, ensure_ascii=False)
        return [ReadResourceContents(content=body, mime_type="application/json")]

    return server


def _trusted_place(server: Server) -> dict[str, Any] | None:
    """Место с координатами из `_meta`: город, который пользователь подтвердил в /city.

    Модель `_meta` не заполняет. Подпись не нужна: это чтение публичной погоды.
    """
    meta = server.request_context.meta
    place = ((meta.model_extra or {}) if meta is not None else {}).get("place")
    if not isinstance(place, dict):
        return None
    try:
        latitude, longitude = float(place["latitude"]), float(place["longitude"])
        name, country = str(place["name"]), str(place["country"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return None
    return {"name": name, "country": country, "latitude": latitude, "longitude": longitude}


async def _add_reminder(
    deps: Dependencies, server: Server, arguments: dict[str, Any]
) -> dict[str, Any]:
    meta = server.request_context.meta
    extra = (meta.model_extra or {}) if meta is not None else {}
    try:
        context = owner.verify(deps.owner_secret, extra)
    except owner.OwnerError as exc:
        logger.warning("add_reminder отклонён: %s", exc)
        raise ValueError(str(exc)) from None
    args = ReminderIn.model_validate(arguments)
    try:
        when = reminders.resolve_remind_at(args.remind_at, context.timezone, deps.clock())
    except reminders.ReminderError as exc:
        raise ValueError(str(exc)) from None
    reminder_id, created = await deps.create_reminder(
        context.owner_id, args.text, when, context.timezone, context.idempotency_key
    )
    logger.info("add_reminder: напоминание %s, новое=%s.", reminder_id, created)
    return ReminderOut(
        reminder_id=reminder_id,
        remind_at=when.isoformat(),
        timezone=context.timezone,
        created=created,
    ).model_dump()
