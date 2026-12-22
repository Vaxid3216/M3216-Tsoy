from aiogram import Bot
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)

from app.config import Settings
from app.notifications import PermanentDeliveryError, Send, TemporaryDeliveryError


def create_bot(settings: Settings) -> Bot:
    # Одна сессия для getMe, polling и ответов; прямого fallback нет.
    session = AiohttpSession(proxy=settings.telegram_proxy_url or None, timeout=40)
    return Bot(token=settings.bot_token, session=session)


def make_sender(bot: Bot) -> Send:
    """Отправка уведомлений: ошибки Telegram делятся на временные и постоянные."""

    async def send(chat_id: int, text: str) -> None:
        try:
            await bot.send_message(chat_id, text, parse_mode=None)
        except TelegramRetryAfter as exc:
            raise TemporaryDeliveryError("rate_limited", exc.retry_after) from None
        except (TelegramNetworkError, TelegramServerError):
            raise TemporaryDeliveryError("telegram_unavailable") from None
        except TelegramAPIError as exc:
            raise PermanentDeliveryError(type(exc).__name__) from None

    return send
