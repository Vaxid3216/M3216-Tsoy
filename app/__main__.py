import argparse
import asyncio
import logging

from aiogram import Dispatcher

from app.agent.supervisor import Supervisor
from app.assistant import Assistant, PgStorage
from app.city import CityService
from app.config import ConfigError, Settings
from app.db import create_pool
from app.handlers.assistant import build_router
from app.handlers.dedup import UpdateDedupMiddleware
from app.health import HealthState, start_health_server
from app.llm import LLMClient
from app.logging_setup import configure_logging
from app.mcp_client import McpClient
from app.mcp_server.weather import make_fetch_json
from app.notifications import BriefingService, NotificationWorker, PgNotifications
from app.storage import ensure_schema
from app.telegram import create_bot, make_sender

logger = logging.getLogger("app")


async def run(settings: Settings) -> None:
    state = HealthState()
    bot = create_bot(settings)
    runner = None
    worker_task = None
    llm = LLMClient(settings)
    mcp = McpClient(settings)
    try:
        state.pool = await create_pool(settings)
        logger.info("PostgreSQL подключён: SELECT 1 выполнен.")
        await ensure_schema(state.pool)
        store = PgStorage(state.pool)
        assistant = Assistant(store, llm, settings)
        # Недоступный MCP-сервер не мешает запуску: бот работает без инструментов.
        if not await mcp.start():
            logger.warning("MCP-сервер недоступен: бот запущен без инструментов.")
        city = CityService(store, make_fetch_json(settings.weather_proxy_url))
        agent = Supervisor(store, llm, mcp, settings, city)
        queue = PgNotifications(state.pool)
        worker = NotificationWorker(queue, store, BriefingService(agent, queue), make_sender(bot))
        # Начальная проверка токена и маршрута через прокси ограничена по времени.
        async with asyncio.timeout(30):
            me = await bot.get_me()
            webhook = await bot.get_webhook_info()
        if webhook.url:
            raise ConfigError(
                "У бота установлен webhook. Удалите его перед запуском polling "
                "или используйте отдельного учебного бота."
            )
        logger.info("Telegram доступен. Бот @%s запускает polling.", me.username)
        dispatcher = Dispatcher()
        dispatcher.update.outer_middleware(UpdateDedupMiddleware(store))
        dispatcher.include_router(build_router())
        runner = await start_health_server(state, settings.health_port)
        state.polling_task = asyncio.create_task(
            dispatcher.start_polling(
                bot,
                db=state.pool,
                assistant=assistant,
                agent=agent,
                allowed_updates=dispatcher.resolve_used_update_types(),
                close_bot_session=False,
            )
        )
        worker_task = asyncio.create_task(worker.run_forever())
        state.initialized = True
        await state.polling_task
    finally:
        state.initialized = False
        if state.polling_task and not state.polling_task.done():
            state.polling_task.cancel()
            await asyncio.gather(state.polling_task, return_exceptions=True)
        if worker_task:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)
        if runner:
            await runner.cleanup()
        await bot.session.close()
        await mcp.close()
        await llm.close()
        if state.pool:
            try:
                async with asyncio.timeout(10):
                    await state.pool.close()
            except TimeoutError:
                state.pool.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="Учебный текстовый эхо-бот")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file)
        settings.require_llm()
        settings.require_mcp()
    except ConfigError as exc:
        print(str(exc))
        return 1
    configure_logging(settings)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
    except Exception:
        logger.exception("Не удалось запустить бот. Проверьте БД, токен и прокси.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
