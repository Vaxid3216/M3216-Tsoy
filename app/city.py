"""Город для ежедневной погоды: поиск, подтверждение, сохранение координат."""

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from app.agent.specialists import WEATHER_FAILED, city_label
from app.mcp_server.weather import FetchJson, WeatherUnavailable, find_places

CONFIRM_TTL_SECONDS = 300
MAX_OPTIONS = 5
STALE = "Этот выбор уже недействителен. Повторите /city."


@dataclass(frozen=True)
class CityOffer:
    text: str
    action_id: str = ""
    labels: list[str] = field(default_factory=list)


class CityService:
    def __init__(self, store: Any, fetch: FetchJson):
        self._store = store
        self._fetch = fetch

    async def offer(self, user_id: int, update_id: int, raw: str | None) -> CityOffer:
        """Показывает найденные места; до нажатия кнопки ничего не сохраняется."""
        query = (raw or "").strip()
        if not query or len(query) > 100:
            return CityOffer("Напишите город и страну, например: /city Казань, Россия")
        await self._store.get_user(user_id)
        try:
            places = await find_places(query, self._fetch)
            options = [
                {
                    "name": str(place["name"]),
                    "country": str(place.get("country", "")),
                    "admin1": str(place.get("admin1", "")),
                    "latitude": float(place["latitude"]),
                    "longitude": float(place["longitude"]),
                }
                for place in places[:MAX_OPTIONS]
            ]
        except (WeatherUnavailable, KeyError, TypeError, ValueError):
            return CityOffer(WEATHER_FAILED)
        if not options:
            return CityOffer("Такой город не найден. Проверьте название и страну.")
        action_id, _ = await self._store.prepare_action(
            user_id, update_id, "set_city", {"options": options}, CONFIRM_TTL_SECONDS
        )
        return CityOffer(
            "Выберите город для утренней сводки:",
            str(action_id),
            [city_label(option) for option in options],
        )

    async def confirm(self, user_id: int, action_id: UUID, index: int) -> str:
        action = await self._store.get_action(user_id, action_id)
        if action is None or action["tool"] != "set_city":
            return STALE
        options = action["args"]["options"]
        if not 0 <= index < len(options):
            return STALE
        if await self._store.begin_execution(user_id, action_id) is None:
            await self._store.expire_action(user_id, action_id)
            return STALE
        await self._store.set_city(user_id, options[index])
        await self._store.finish_action(user_id, action_id, True)
        return f"Город сохранён: {city_label(options[index])}."
