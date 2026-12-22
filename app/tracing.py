"""Трассировка: trace объединяет этапы (span) одной операции.

В этапах только имена операций, длительности, статусы, коды ошибок и число токенов.
Текстов сообщений, промптов, документов и аргументов здесь нет по построению: у Span
нет поля, куда их можно записать.
"""

import logging
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

logger = logging.getLogger("app.tracing")


@dataclass
class Span:
    """Этап операции. Отсутствующие необязательные данные представлены как None."""

    component: str
    operation: str
    span_id: UUID = field(default_factory=uuid4)
    parent_span_id: UUID | None = None
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    status: str = "ok"
    tool_name: str | None = None
    model_name: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error_code: str | None = None

    def fail(self, error_code: str) -> None:
        self.status, self.error_code = "error", error_code

    @property
    def duration_ms(self) -> int:
        end = self.finished_at or self.started_at
        return int((end - self.started_at).total_seconds() * 1000)


@dataclass
class Trace:
    user_id: int
    operation: str
    trace_id: UUID = field(default_factory=uuid4)
    request_id: UUID = field(default_factory=uuid4)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    status: str = "ok"
    spans: list[Span] = field(default_factory=list)


_current: ContextVar[tuple[Trace, UUID | None] | None] = ContextVar("trace", default=None)


def current_trace() -> Trace | None:
    state = _current.get()
    return state[0] if state else None


@contextmanager
def span(component: str, operation: str, **attributes: Any) -> Iterator[Span]:
    """Этап текущей трассы; без активной трассы ничего не записывается."""
    item = Span(str(component), operation, **attributes)
    state = _current.get()
    if state is None:
        yield item
        return
    trace, parent = state
    item.parent_span_id = parent
    trace.spans.append(item)
    token = _current.set((trace, item.span_id))
    started = time.monotonic()
    try:
        yield item
    except BaseException as exc:
        if item.status == "ok":
            item.fail(type(exc).__name__)
        raise
    finally:
        item.finished_at = item.started_at + timedelta(seconds=time.monotonic() - started)
        _current.reset(token)


class Tracer:
    """Открывает трассу и сохраняет её после завершения операции."""

    def __init__(self, store: Any):
        self._store = store

    @asynccontextmanager
    async def trace(self, user_id: int, operation: str) -> AsyncIterator[Trace]:
        item = Trace(user_id=user_id, operation=operation)
        token = _current.set((item, None))
        started = time.monotonic()
        try:
            yield item
        except BaseException:
            item.status = "error"
            raise
        finally:
            _current.reset(token)
            item.finished_at = item.started_at + timedelta(seconds=time.monotonic() - started)
            if any(part.status == "error" for part in item.spans):
                item.status = "error"
            try:
                await self._store.save_trace(item)
            except Exception as exc:  # трасса не должна ломать ответ пользователю
                logger.warning("Трасса не сохранена: %s.", type(exc).__name__)


def render_trace(row: dict[str, Any]) -> str:
    """Текст для `/trace`: порядок этапов, длительность, статус, инструменты."""
    spans = row["spans"]
    depth: dict[Any, int] = {}
    lines = [
        f"Трасса {row['trace_id']}",
        f"Операция: {row['operation']}, статус: {row['status']}, {row['duration_ms']} мс",
        f"Начало: {row['started_at']:%d.%m.%Y %H:%M:%S} UTC",
        "",
    ]
    for number, item in enumerate(spans, 1):
        level = depth.get(item["parent_span_id"], -1) + 1
        depth[item["span_id"]] = level
        line = f"{'  ' * level}{number}. {item['component']}/{item['operation']}"
        if item["tool_name"]:
            line += f" [{item['tool_name']}]"
        line += f": {item['duration_ms']} мс, {item['status']}"
        if item["error_code"]:
            line += f" ({item['error_code']})"
        if item["input_tokens"] is not None or item["output_tokens"] is not None:
            line += f", токены {item['input_tokens'] or '?'}/{item['output_tokens'] or '?'}"
        lines.append(line)
    if not spans:
        lines.append("Этапов нет.")
    return "\n".join(lines)
