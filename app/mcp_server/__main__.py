"""Запуск MCP-сервера на stdio: `python -m app.mcp_server`."""

import asyncio
import logging
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import asyncpg
from mcp.server.stdio import stdio_server

from app import storage
from app.config import Settings
from app.db import create_pool
from app.mcp_server import weather
from app.mcp_server.server import Dependencies, build_server


async def main(clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
    # stdout занят протоколом MCP, журнал только в stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    # Серверу нужны только БД, расписание, секрет и прокси погоды; токена бота у него нет.
    env = os.environ
    settings = Settings(
        bot_token="",
        postgres_password=env.get("POSTGRES_PASSWORD", ""),
        postgres_host=env.get("POSTGRES_HOST", "127.0.0.1"),
        postgres_port=int(env.get("POSTGRES_PORT", "5432")),
        postgres_db=env.get("POSTGRES_DB", "bot"),
        postgres_user=env.get("POSTGRES_USER", "bot"),
        schedule_file=env.get("SCHEDULE_FILE", "data/schedule.json"),
        schedule_timezone=env.get("SCHEDULE_TIMEZONE", "Europe/Moscow"),
        mcp_owner_secret=env.get("MCP_OWNER_SECRET", ""),
        weather_proxy_url=env.get("WEATHER_PROXY_URL", ""),
    )
    pool: asyncpg.Pool | None = None

    async def create_reminder(
        owner_id: int, text: str, remind_at: datetime, timezone: str, key: str
    ) -> tuple[int, bool]:
        nonlocal pool
        if pool is None:
            pool = await create_pool(settings)
        return await storage.create_reminder(pool, owner_id, text, remind_at, timezone, key)

    deps = Dependencies(
        schedule_file=Path(settings.schedule_file),
        schedule_timezone=settings.schedule_timezone,
        owner_secret=settings.mcp_owner_secret,
        fetch_json=weather.make_fetch_json(settings.weather_proxy_url),
        create_reminder=create_reminder,
        clock=clock,
        materials_dir=Path(env.get("MATERIALS_DIR", "data/materials")),
    )
    server = build_server(deps)
    try:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())
    finally:
        if pool is not None:
            await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
