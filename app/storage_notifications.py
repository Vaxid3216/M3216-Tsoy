"""Репозиторий уведомлений: настройки, очередь исходящих сообщений и её состояния.

Текущее время всегда приходит параметром: так проверяются границы без ожидания.
"""

import json
from datetime import date, datetime, timedelta
from uuid import uuid4

import asyncpg

MAX_ATTEMPTS = 3
REMINDER_GRACE = timedelta(minutes=15)


async def save_chat(db: asyncpg.Pool, user_id: int, chat_id: int) -> None:
    await db.execute(
        "INSERT INTO users (user_id, destination_chat_id) VALUES ($1, $2) "
        "ON CONFLICT (user_id) DO UPDATE SET destination_chat_id = EXCLUDED.destination_chat_id "
        "WHERE users.destination_chat_id IS DISTINCT FROM EXCLUDED.destination_chat_id",
        user_id,
        chat_id,
    )


async def set_city(db: asyncpg.Pool, user_id: int, city: dict) -> None:
    await db.execute(
        "UPDATE users SET city = $2::jsonb WHERE user_id = $1",
        user_id,
        json.dumps(city, ensure_ascii=False),
    )


async def set_briefing(db: asyncpg.Pool, user_id: int, enabled: bool) -> None:
    await db.execute("UPDATE users SET briefing_enabled = $2 WHERE user_id = $1", user_id, enabled)


async def briefing_subscribers(db: asyncpg.Pool) -> list[dict]:
    """Пользователи с согласием, часовым поясом, городом и известным личным чатом."""
    rows = await db.fetch(
        "SELECT user_id, timezone, destination_chat_id AS chat_id FROM users "
        "WHERE briefing_enabled AND timezone IS NOT NULL AND city IS NOT NULL "
        "AND destination_chat_id IS NOT NULL"
    )
    return [dict(row) for row in rows]


async def reminders_between(
    db: asyncpg.Pool, user_id: int, start: datetime, end: datetime
) -> list[dict]:
    rows = await db.fetch(
        "SELECT text, remind_at, status FROM reminders "
        "WHERE owner_id = $1 AND remind_at >= $2 AND remind_at < $3 ORDER BY remind_at",
        user_id,
        start,
        end,
    )
    return [dict(row) for row in rows]


async def enqueue_due_reminders(db: asyncpg.Pool, now: datetime) -> int:
    """Готовит отправку наступивших напоминаний; одно напоминание даёт одно задание."""
    async with db.acquire() as connection, connection.transaction():
        await connection.execute(
            "UPDATE reminders SET status = 'missed' WHERE status = 'scheduled' AND remind_at < $1",
            now - REMINDER_GRACE,
        )
        due = await connection.fetch(
            "SELECT r.id, r.owner_id, r.text, r.remind_at, u.destination_chat_id "
            "FROM reminders r JOIN users u ON u.user_id = r.owner_id "
            "WHERE r.status = 'scheduled' AND r.remind_at <= $1 "
            "AND u.destination_chat_id IS NOT NULL "
            "ORDER BY r.remind_at LIMIT 100 FOR UPDATE OF r SKIP LOCKED",
            now,
        )
        for row in due:
            await connection.execute(
                "INSERT INTO notifications (id, event_key, user_id, kind, reminder_id, chat_id, "
                "body, scheduled_at, deadline_at, next_attempt_at) "
                "VALUES ($1, $2, $3, 'reminder_delivery', $4, $5, $6, $7, $8, $9) "
                "ON CONFLICT (event_key) DO NOTHING",
                uuid4(),
                f"reminder:{row['id']}",
                row["owner_id"],
                row["id"],
                row["destination_chat_id"],
                row["text"],
                row["remind_at"],
                row["remind_at"] + REMINDER_GRACE,
                now,
            )
            await connection.execute(
                "UPDATE reminders SET status = 'queued' WHERE id = $1", row["id"]
            )
    return len(due)


async def enqueue_briefing(
    db: asyncpg.Pool,
    user_id: int,
    chat_id: int,
    local_date: date,
    scheduled_at: datetime,
    deadline_at: datetime,
    now: datetime,
) -> bool:
    """Одна сводка на пару «пользователь и локальная дата»; False, если уже есть."""
    row = await db.fetchrow(
        "INSERT INTO notifications (id, event_key, user_id, kind, chat_id, scheduled_at, "
        "deadline_at, next_attempt_at) VALUES ($1, $2, $3, 'daily_briefing', $4, $5, $6, $7) "
        "ON CONFLICT (event_key) DO NOTHING RETURNING id",
        uuid4(),
        f"briefing:{user_id}:{local_date.isoformat()}",
        user_id,
        chat_id,
        scheduled_at,
        deadline_at,
        now,
    )
    return row is not None


async def _sync_reminders(connection: asyncpg.Connection, status: str, ids: list[int]) -> None:
    if ids:
        await connection.execute(
            "UPDATE reminders SET status = $1 WHERE id = ANY($2::bigint[])", status, ids
        )


async def close_expired(db: asyncpg.Pool, now: datetime) -> None:
    """Закрывает просроченные задания и те, у которых попытки кончились при сбое."""
    async with db.acquire() as connection, connection.transaction():
        for status, code, condition in (
            ("missed", "deadline", "deadline_at < $1"),
            ("failed", "attempts_exhausted", f"attempts >= {MAX_ATTEMPTS}"),
        ):
            rows = await connection.fetch(
                "UPDATE notifications SET status = $2, error_code = coalesce(error_code, $3), "
                "locked_until = NULL "
                "WHERE (status = 'pending' OR (status = 'sending' AND locked_until < $1)) "
                f"AND {condition} RETURNING reminder_id",
                now,
                status,
                code,
            )
            ids = [row["reminder_id"] for row in rows if row["reminder_id"] is not None]
            await _sync_reminders(connection, status, ids)


async def claim(db: asyncpg.Pool, now: datetime, lease: timedelta) -> dict | None:
    """Забирает одно задание в работу. Аренда истекла у упавшего процесса: берём снова."""
    row = await db.fetchrow(
        "UPDATE notifications SET status = 'sending', attempts = attempts + 1, locked_until = $2 "
        "WHERE id = (SELECT id FROM notifications "
        "WHERE ((status = 'pending' AND next_attempt_at <= $1) "
        "OR (status = 'sending' AND locked_until < $1)) "
        f"AND attempts < {MAX_ATTEMPTS} AND deadline_at >= $1 "
        "ORDER BY scheduled_at LIMIT 1 FOR UPDATE SKIP LOCKED) "
        "RETURNING id, user_id, kind, reminder_id, chat_id, body, scheduled_at, deadline_at, "
        "attempts",
        now,
        now + lease,
    )
    return None if row is None else dict(row)


async def save_body(db: asyncpg.Pool, job: dict, body: str) -> None:
    """Готовый текст сохраняется до отправки: повтор не собирает сводку заново."""
    await db.execute(
        "UPDATE notifications SET body = $3 WHERE id = $1 AND attempts = $2 AND status = 'sending'",
        job["id"],
        job["attempts"],
        body,
    )


async def retry_later(db: asyncpg.Pool, job: dict, at: datetime, error_code: str) -> None:
    await db.execute(
        "UPDATE notifications SET status = 'pending', next_attempt_at = $3, error_code = $4, "
        "locked_until = NULL WHERE id = $1 AND attempts = $2 AND status = 'sending'",
        job["id"],
        job["attempts"],
        at,
        error_code,
    )


async def finish(
    db: asyncpg.Pool, job: dict, status: str, now: datetime, error_code: str | None = None
) -> bool:
    """Конечное состояние. Номер попытки не даёт опоздавшему процессу изменить чужой итог."""
    async with db.acquire() as connection, connection.transaction():
        row = await connection.fetchrow(
            "UPDATE notifications SET status = $3, error_code = $4, locked_until = NULL, "
            "sent_at = CASE WHEN $3 = 'sent' THEN $5::timestamptz END "
            "WHERE id = $1 AND attempts = $2 AND status = 'sending' RETURNING reminder_id",
            job["id"],
            job["attempts"],
            status,
            error_code,
            now,
        )
        if row is None:
            return False
        if row["reminder_id"] is not None:
            await _sync_reminders(connection, status, [row["reminder_id"]])
    return True
