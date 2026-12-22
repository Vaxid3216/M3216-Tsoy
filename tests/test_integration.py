"""RUN_INTEGRATION=1 python -m pytest -m integration -v.

Тест создаёт собственные контейнер и volume; пользовательскую БД не использует.
"""

import asyncio
import json
import os
import secrets
import socket
import time
from dataclasses import replace
from datetime import UTC, datetime

import asyncpg
import pytest

from app.config import Settings
from app.db import create_pool
from app.health import HealthState, health_result
from scripts.common import CommandError, run_command

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_INTEGRATION") != "1",
        reason="Включите RUN_INTEGRATION=1 для Docker-тестов",
    ),
]


@pytest.fixture
def database():
    name = "itmo-test-" + secrets.token_hex(6)
    volume = name + "-data"
    password = secrets.token_urlsafe(24)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    def docker(*args):
        return run_command(["docker", *args], label="Интеграционный Docker-тест", timeout=180)

    def wait_until_ready():
        deadline = time.monotonic() + 60
        while True:
            try:
                docker("exec", name, "pg_isready", "-h", "127.0.0.1", "-U", "bot", "-d", "bot")
                return
            except CommandError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)

    docker("info")
    docker("volume", "create", volume)
    try:
        docker(
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"127.0.0.1:{port}:5432",
            "-e",
            "POSTGRES_DB=bot",
            "-e",
            "POSTGRES_USER=bot",
            "-e",
            f"POSTGRES_PASSWORD={password}",
            "--mount",
            f"type=volume,source={volume},target=/var/lib/postgresql/data",
            "postgres:16-bookworm",
        )
        info = json.loads(docker("inspect", name))[0]
        assert int(info["NetworkSettings"]["Ports"]["5432/tcp"][0]["HostPort"]) == port
        wait_until_ready()
        yield (
            Settings(
                bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk",
                postgres_password=password,
                postgres_port=port,
            ),
            docker,
            wait_until_ready,
            name,
        )
    finally:
        try:
            docker("rm", "-f", name)
        finally:
            docker("volume", "rm", volume)


async def test_real_db_password_restart_health_and_persistence(database):
    # Arrange
    settings, docker, wait_until_ready, name = database
    pool = await create_pool(settings)
    task = asyncio.create_task(asyncio.Event().wait())
    state = HealthState(pool=pool, initialized=True, polling_task=task)
    try:
        await pool.execute("CREATE TABLE integration_probe (value text NOT NULL)")
        await pool.execute("INSERT INTO integration_probe VALUES ($1)", "Сохранилось 👋")
        # Act / Assert: реальное подключение и ошибка пароля.
        assert (await health_result(state))[0] == 200
        with pytest.raises(asyncpg.InvalidPasswordError):
            await create_pool(replace(settings, postgres_password="wrong-password"))
        # Act / Assert: потеря соединения и сохранность данных после запуска.
        await asyncio.to_thread(docker, "stop", name)
        assert (await health_result(state))[0] == 503
        await asyncio.to_thread(docker, "start", name)
        await asyncio.to_thread(wait_until_ready)
        for _ in range(60):
            if (await health_result(state))[0] == 200:
                break
            await asyncio.sleep(1)
        assert (await health_result(state))[0] == 200
        assert await pool.fetchval("SELECT value FROM integration_probe") == "Сохранилось 👋"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await pool.close()


async def test_pending_actions_confirmation_is_atomic_isolated_and_idempotent(database):
    # Arrange
    from app import storage

    settings, *_ = database
    pool = await create_pool(settings)
    try:
        await storage.ensure_schema(pool)
        await storage.ensure_schema(pool)  # повторное применение схемы безопасно
        for user_id in (1, 2):
            await storage.get_or_create_user(pool, user_id)
        args = {"text": "отправить отчёт", "remind_at": "2030-01-01T18:30:00+03:00"}

        # Act / Assert: один и тот же update даёт одно действие.
        action_id, created = await storage.prepare_action(pool, 1, 100, "add_reminder", args)
        again, created_again = await storage.prepare_action(pool, 1, 100, "add_reminder", args)
        assert (created, created_again, again) == (True, False, action_id)

        # Чужой пользователь не видит и не подтверждает действие (T11).
        assert await storage.get_action(pool, 2, action_id) is None
        assert await storage.begin_execution(pool, 2, action_id) is None
        assert await storage.cancel_action(pool, 2, action_id) is False

        # Конкурентное двойное подтверждение: выигрывает ровно одно (T10).
        results = await asyncio.gather(
            *(storage.begin_execution(pool, 1, action_id) for _ in range(5))
        )
        winners = [r for r in results if r is not None]
        assert len(winners) == 1
        assert winners[0]["args"] == args

        # Два вызова add_reminder с ключом действия дают одно напоминание.
        when = datetime(2030, 1, 1, 15, 30, tzinfo=UTC)
        key = str(action_id)
        first = await storage.create_reminder(pool, 1, "x", when, "Europe/Moscow", key)
        second = await storage.create_reminder(pool, 1, "x", when, "Europe/Moscow", key)
        assert first[1] is True and second == (first[0], False)
        assert len(await storage.list_reminders(pool, 1)) == 1
        assert await storage.list_reminders(pool, 2) == []

        # Завершение и повторные переходы.
        assert await storage.finish_action(pool, 1, action_id, success=True) is True
        assert await storage.finish_action(pool, 1, action_id, success=False) is False
        assert (await storage.get_action(pool, 1, action_id))["status"] == "executed"
        assert await storage.cancel_action(pool, 1, action_id) is False

        # Отмена блокирует подтверждение; просроченное действие не выполняется.
        cancelled, _ = await storage.prepare_action(pool, 1, 101, "add_reminder", args)
        assert await storage.cancel_action(pool, 1, cancelled) is True
        assert await storage.begin_execution(pool, 1, cancelled) is None
        expired, _ = await storage.prepare_action(pool, 1, 102, "add_reminder", args, ttl_seconds=0)
        assert await storage.begin_execution(pool, 1, expired) is None
        assert await storage.expire_action(pool, 1, expired) is True
        assert (await storage.get_action(pool, 1, expired))["status"] == "expired"

        # Дедупликация update и аудит.
        assert await storage.mark_update_processed(pool, 555) is True
        assert await storage.mark_update_processed(pool, 555) is False
        await storage.add_audit(
            pool, 1, "call_tool", "passed", "success", tool="get_weather", args_summary="Казань"
        )
        last = await storage.last_audit(pool, 1)
        assert (last["tool"], last["args_summary"]) == ("get_weather", "Казань")
        assert await storage.last_audit(pool, 2) is None

        # Источник ответа хранится вместе с сообщением.
        from app.assistant import PgStorage

        store = PgStorage(pool)
        await store.add_message(2, "user", "погода?")
        await store.add_message(2, "assistant", "7 °C", ("get_weather",))
        assert await store.history(2, 10) == [
            {"role": "user", "content": "погода?"},
            {"role": "assistant", "content": "7 °C", "sources": ("get_weather",)},
        ]

        # Часовой пояс сохраняется, ограничения БД не пускают неверный статус.
        await storage.set_timezone(pool, 1, "Europe/Moscow")
        assert await storage.get_timezone(pool, 1) == "Europe/Moscow"
        assert await storage.get_timezone(pool, 2) is None
        with pytest.raises(asyncpg.CheckViolationError):
            await pool.execute("UPDATE pending_actions SET status = 'weird'")
    finally:
        await pool.close()


async def test_real_mcp_server_writes_reminder_to_postgres_once(database):
    # Arrange: настоящие MCP-сервер (дочерний процесс) и PostgreSQL.
    from app import storage
    from app.mcp_client import McpClient

    settings, *_ = database
    settings = replace(settings, mcp_owner_secret="integration-secret-0123456789")
    pool = await create_pool(settings)
    client = McpClient(settings)
    try:
        await storage.ensure_schema(pool)
        await storage.get_or_create_user(pool, 7)
        assert await client.start() is True
        args = {"text": "интеграция", "remind_at": "2036-01-01T10:00:00+03:00"}
        # Act
        first = await client.call_add_reminder(args, 7, "key-1", "Europe/Moscow")
        again = await client.call_add_reminder(args, 7, "key-1", "Europe/Moscow")
        unsigned = await client.call_tool("add_reminder", args)
        # Assert
        assert first.structured["created"] is True
        assert again.structured["created"] is False
        assert again.structured["reminder_id"] == first.structured["reminder_id"]
        assert unsigned.is_error
        rows = await storage.list_reminders(pool, 7)
        assert [row["text"] for row in rows] == ["интеграция"]
    finally:
        await client.close()
        await pool.close()


async def test_notifications_queue_on_real_postgres(database):
    """Подготовка без дублей, границы опоздания, повторы и восстановление после сбоя."""
    from datetime import date, timedelta

    from app import storage
    from app import storage_notifications as repo
    from app.notifications import (
        NotificationWorker,
        PermanentDeliveryError,
        PgNotifications,
        TemporaryDeliveryError,
    )

    settings, *_ = database
    pool = await create_pool(settings)
    start = datetime(2030, 1, 1, 12, 0, tzinfo=UTC)
    minute = timedelta(minutes=1)
    clock = [start]
    outcome = []  # что ответит «Telegram»: None или исключение
    sent = []

    class Store:
        async def save_trace(self, trace):
            pass

    async def send(chat_id, text):
        error = outcome.pop(0) if outcome else None
        if error:
            raise error
        sent.append((chat_id, text))

    async def remind(key, when, owner=1):
        return (await storage.create_reminder(pool, owner, key, when, "Europe/Moscow", key))[0]

    async def state(reminder_id):
        return await pool.fetchval("SELECT status FROM reminders WHERE id = $1", reminder_id)

    async def row(key):
        return await pool.fetchrow("SELECT * FROM notifications WHERE event_key = $1", key)

    queue = PgNotifications(pool)
    worker = NotificationWorker(queue, Store(), None, send, clock=lambda: clock[0])
    try:
        await storage.ensure_schema(pool)
        await storage.ensure_schema(pool)
        for user_id in (1, 2):
            await storage.get_or_create_user(pool, user_id)
        await repo.save_chat(pool, 1, 9001)

        # Границы: ровно 15 минут отправляется, на секунду больше нет, будущее ждёт.
        edge = await remind("edge", start - 15 * minute)
        late = await remind("late", start - 15 * minute - timedelta(seconds=1))
        future = await remind("future", start + minute)
        no_chat = await remind("no-chat", start, owner=2)
        await worker.run_once()
        assert [text.splitlines()[0] for _, text in sent] == ["Напоминание: edge"]
        assert sent[0][0] == 9001 and "с задержкой" in sent[0][1]
        states = [await state(item) for item in (edge, late, future, no_chat)]
        assert states == ["sent", "missed", "scheduled", "scheduled"]

        # Подготовка: два последовательных и два конкурентных запуска дают одно задание.
        clock[0] = start + minute
        await asyncio.gather(*(queue.enqueue_due_reminders(clock[0]) for _ in range(2)))
        await queue.enqueue_due_reminders(clock[0])
        await queue.enqueue_due_reminders(clock[0])
        count = "SELECT count(*) FROM notifications WHERE event_key = $1"
        assert await pool.fetchval(count, f"reminder:{future}") == 1
        day = (1, 9001, date(2030, 1, 1), start, start + 60 * minute, start)
        created = await asyncio.gather(*(queue.enqueue_briefing(*day) for _ in range(2)))
        assert sorted(created) == [False, True]
        assert await queue.enqueue_briefing(*day) is False
        await pool.execute("DELETE FROM notifications WHERE kind = 'daily_briefing'")

        # Конкурентный захват: задание достаётся одному исполнителю.
        claims = await asyncio.gather(*(queue.claim(clock[0], minute) for _ in range(3)))
        (first,) = [item for item in claims if item]
        # «Падение» во время отправки: до конца аренды задание не трогают, потом берут снова.
        assert await queue.claim(clock[0], minute) is None
        clock[0] += 2 * minute
        await worker.run_once()
        assert "future" in sent[-1][1] and await state(future) == "sent"
        # Очнувшийся первый процесс не может переписать итог.
        assert await queue.finish(first, "failed", clock[0], "late") is False
        assert await state(future) == "sent"

        # Временная ошибка: две паузы, затем третья попытка исчерпывает лимит.
        retry = await remind("retry", clock[0])
        outcome[:] = [TemporaryDeliveryError("net")] * 3
        await worker.run_once()
        assert (await row(f"reminder:{retry}"))["status"] == "pending"
        await worker.run_once()  # рано: пауза ещё не прошла
        assert (await row(f"reminder:{retry}"))["attempts"] == 1
        for pause in (timedelta(seconds=30), 2 * minute):
            clock[0] += pause
            await worker.run_once()
        failed = await row(f"reminder:{retry}")
        assert (failed["status"], failed["attempts"], failed["error_code"]) == ("failed", 3, "net")
        assert await state(retry) == "failed" and outcome == []

        # Временная ошибка, затем успех; постоянная ошибка без повторов.
        recovered, blocked = await remind("again", clock[0]), await remind("blocked", clock[0])
        outcome[:] = [TemporaryDeliveryError("net"), PermanentDeliveryError("blocked")]
        await worker.run_once()
        clock[0] += timedelta(seconds=30)
        await worker.run_once()
        assert (await state(recovered), await state(blocked)) == ("sent", "failed")

        # Исполнитель падал трижды: задание закрывается, а не крутится вечно.
        crashed = await remind("crash", clock[0])
        await queue.enqueue_due_reminders(clock[0])
        for _ in range(3):
            assert await queue.claim(clock[0], minute)
            clock[0] += 2 * minute
        await worker.run_once()
        assert await state(crashed) == "failed"
        with pytest.raises(asyncpg.CheckViolationError):
            await pool.execute("UPDATE notifications SET status = 'weird'")
    finally:
        await pool.close()


async def test_traces_are_visible_only_to_owner_on_real_postgres(database):
    from datetime import timedelta

    from app import storage, storage_traces
    from app.assistant import PgStorage
    from app.tracing import Tracer, span

    settings, *_ = database
    pool = await create_pool(settings)
    try:
        await storage.ensure_schema(pool)
        for user_id in (1, 2):
            await storage.get_or_create_user(pool, user_id)
        store = PgStorage(pool)
        city = {"name": "Казань", "country": "Россия", "admin1": "Татарстан"}
        await store.set_city(1, city)
        await store.set_briefing(1, True)
        user = await store.get_user(1)
        assert user["city"] == city and user["briefing_enabled"] is True

        async with Tracer(store).trace(1, "user_query") as trace:
            with span("lifestyle", "handle"):
                with span("lifestyle", "call_tool", tool_name="get_weather") as inner:
                    inner.fail("tool_error")
        mine = await store.get_trace(1)
        assert mine["trace_id"] == trace.trace_id and mine["status"] == "error"
        assert [item["tool_name"] for item in mine["spans"]] == [None, "get_weather"]
        assert mine["spans"][1]["parent_span_id"] == mine["spans"][0]["span_id"]
        assert await store.get_trace(2, trace.trace_id) is None
        assert await store.get_trace(2) is None
        await storage_traces.delete_old_traces(pool, trace.started_at + timedelta(days=1))
        assert await store.get_trace(1) is None
        assert await pool.fetchval("SELECT count(*) FROM trace_spans") == 0
    finally:
        await pool.close()
