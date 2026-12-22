"""Репозиторий трасс: сохранение, чтение владельцем, срок хранения."""

from datetime import datetime
from uuid import UUID

import asyncpg

from app.tracing import Trace


async def save_trace(db: asyncpg.Pool, trace: Trace) -> None:
    async with db.acquire() as connection, connection.transaction():
        await connection.execute(
            "INSERT INTO traces "
            "(trace_id, request_id, user_id, operation, status, started_at, finished_at) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7)",
            trace.trace_id,
            trace.request_id,
            trace.user_id,
            trace.operation,
            trace.status,
            trace.started_at,
            trace.finished_at,
        )
        await connection.executemany(
            "INSERT INTO trace_spans (span_id, trace_id, parent_span_id, position, component, "
            "operation, status, started_at, finished_at, tool_name, model_name, input_tokens, "
            "output_tokens, error_code) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)",
            [
                (
                    item.span_id,
                    trace.trace_id,
                    item.parent_span_id,
                    position,
                    item.component,
                    item.operation,
                    item.status,
                    item.started_at,
                    item.finished_at or item.started_at,
                    item.tool_name,
                    item.model_name,
                    item.input_tokens,
                    item.output_tokens,
                    item.error_code,
                )
                for position, item in enumerate(trace.spans)
            ],
        )


async def get_trace(db: asyncpg.Pool, user_id: int, trace_id: UUID | None) -> dict | None:
    """Трасса пользователя: последняя или с указанным id. Чужая трасса не находится."""
    row = await db.fetchrow(
        "SELECT trace_id, operation, status, started_at, "
        "(extract(epoch FROM finished_at - started_at) * 1000)::int AS duration_ms "
        "FROM traces WHERE user_id = $1 AND ($2::uuid IS NULL OR trace_id = $2) "
        "ORDER BY started_at DESC LIMIT 1",
        user_id,
        trace_id,
    )
    if row is None:
        return None
    spans = await db.fetch(
        "SELECT span_id, parent_span_id, component, operation, status, tool_name, input_tokens, "
        "output_tokens, error_code, "
        "(extract(epoch FROM finished_at - started_at) * 1000)::int AS duration_ms "
        "FROM trace_spans WHERE trace_id = $1 ORDER BY position",
        row["trace_id"],
    )
    return {**row, "spans": [dict(item) for item in spans]}


async def delete_old_traces(db: asyncpg.Pool, before: datetime) -> None:
    await db.execute("DELETE FROM traces WHERE started_at < $1", before)
