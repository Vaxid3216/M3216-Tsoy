"""Типизированные контракты между Router, Supervisor и специалистами (лаба 3)."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

Target = Literal["schedule", "knowledge", "lifestyle", "general", "clarify"]
Status = Literal["success", "needs_clarification", "not_found", "failed"]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RouteDecision(_Contract):
    """Предложение Router. Прав не даёт: их проверяет политика доступа."""

    target: Target
    reason: str = Field(max_length=300)
    confidence: float = Field(ge=0, le=1)


class AgentRequest(_Contract):
    """Запрос специалисту. Все поля, кроме text, заполняет приложение."""

    request_id: UUID
    trace_id: UUID
    actor_id: int
    text: str = Field(min_length=1)
    intent: Literal["user_query", "daily_briefing"]
    occurred_at: AwareDatetime
    timezone: str

    @field_validator("timezone")
    @classmethod
    def _iana(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (KeyError, ValueError, OSError):
            raise ValueError("нужна зона IANA") from None
        return value

    @property
    def local_time(self) -> datetime:
        return self.occurred_at.astimezone(ZoneInfo(self.timezone))


class Lesson(_Contract):
    start: str
    end: str
    title: str
    location: str


class ScheduleDay(_Contract):
    date: str
    lessons: list[Lesson]


class ScheduleFacts(_Contract):
    kind: Literal["schedule"] = "schedule"
    days: list[ScheduleDay] = []
    prepared_action_id: str | None = None


class Source(_Contract):
    document_id: str
    title: str
    fragment: str


class KnowledgeFacts(_Contract):
    kind: Literal["knowledge"] = "knowledge"
    sources: list[Source] = Field(min_length=1)


class WeatherFacts(_Contract):
    kind: Literal["weather"] = "weather"
    place: str
    country: str
    temperature_c: float
    conditions: str
    wind_speed: float
    wind_unit: str
    observed_at: str
    timezone: str


class EmptyFacts(_Contract):
    kind: Literal["empty"] = "empty"


Facts = Annotated[
    ScheduleFacts | KnowledgeFacts | WeatherFacts | EmptyFacts, Field(discriminator="kind")
]


class AgentResult(_Contract):
    """Результат специалиста. Статус, инструменты и факты определяет приложение."""

    status: Status
    message: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    facts: Facts = EmptyFacts()
    used_tools: list[str] = []
    error_code: str | None = None
