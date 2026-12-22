"""Эксперимент лабораторной 3: выбор специалиста для 15 запросов.

Запуск: python -m scripts.eval_agents --version 1 --note "что изменено"
Повтор только ошибочных случаев прошлой версии: добавьте --retry-errors.
Модель и MCP-сервер настоящие, хранилище в памяти: напоминания не создаются. Ключи не
печатаются и не сохраняются. Результат дописывается в docs/lab3-routing-results.json.
"""

import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.agent.router import RouteError
from app.agent.supervisor import MIN_CONFIDENCE, Supervisor
from app.city import CityService
from app.config import Settings
from app.llm import LLMClient, LLMError
from app.mcp_client import McpClient
from app.mcp_server.weather import find_places, make_fetch_json

CASES = Path("docs/evaluation/lab3-routing.json")
OUT = Path("docs/lab3-routing-results.json")
THRESHOLD = 12
PARALLEL = 3
ATTEMPTS = 3


class MemoryStore:
    """Один пользователь на запрос: подтверждать и записывать в эксперименте нечего."""

    def __init__(self, timezone: str, city: dict | None):
        self.user = {"mode": "study", "temperature": 0.0, "timezone": timezone, "city": city}
        self.trace: Any = None

    async def get_user(self, user_id):
        return dict(self.user)

    async def history(self, user_id, limit):
        return []

    async def add_message(self, *args):
        pass

    async def add_audit(self, *args, **kwargs):
        pass

    async def prepare_action(self, *args):
        return uuid4(), True

    async def save_trace(self, trace):
        self.trace = trace


async def run_case(case: dict, context: dict, city: dict | None, llm, mcp, settings) -> dict:
    now = datetime.fromisoformat(context["now"])
    store = MemoryStore(context["timezone"], city)
    supervisor = Supervisor(store, llm, mcp, settings, CityService(store, None), clock=lambda: now)
    seen: dict[str, Any] = {}
    decide = supervisor._router.decide

    async def remember(text, history):
        for attempt in range(ATTEMPTS):  # повтор только при сбое сервиса модели
            try:
                seen["decision"] = await decide(text, history)
                return seen["decision"]
            except LLMError as exc:
                seen["error"] = str(exc)
                if attempt == ATTEMPTS - 1:
                    raise
                await asyncio.sleep(5)
            except RouteError as exc:
                seen["error"] = str(exc)
                raise

    supervisor._router.decide = remember
    started = time.monotonic()
    async with supervisor.trace(1, "user_query"):
        reply = await supervisor.handle(1, 1, case["query"])
    decision = seen.get("decision")
    if decision is None:
        actual = "clarify" if reply.error_code is None else "error"
    else:
        actual = decision.target if decision.confidence >= MIN_CONFIDENCE else "clarify"
    spans = store.trace.spans
    usage = [item for item in spans if item.input_tokens is not None]
    return {
        "id": case["id"],
        "query": case["query"],
        "expected": case["expected_target"],
        "actual": actual,
        "ok": actual == case["expected_target"],
        "confidence": decision.confidence if decision else None,
        "tools": [item.tool_name for item in spans if item.tool_name],
        "prepared_reminder": reply.confirmation is not None,
        "status": reply.status,
        "error": reply.error_code or (None if decision else seen.get("error")),
        "duration_s": round(time.monotonic() - started, 1),
        "input_tokens": sum(item.input_tokens for item in usage) if usage else None,
        "output_tokens": sum(item.output_tokens or 0 for item in usage) if usage else None,
    }


def read_results() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"versions": []}


async def main(version: int, note: str, retry_errors: bool) -> None:
    settings = Settings.load()
    settings.require_llm()
    spec = json.loads(await asyncio.to_thread(CASES.read_text, "utf-8"))
    context, cases = spec["evaluation_context"], spec["cases"]
    data = await asyncio.to_thread(read_results)
    if retry_errors:
        failed = {row["id"] for row in data["versions"][-1]["cases"] if not row["ok"]}
        cases = [case for case in cases if case["id"] in failed]
    llm = LLMClient(settings)
    mcp = McpClient(settings, server_args=("-m", "scripts.eval_mcp_server", context["now"]))
    limit = asyncio.Semaphore(PARALLEL)
    try:
        if not await mcp.start():
            raise SystemExit("MCP-сервер не запустился: эксперимент невозможен.")
        places = await find_places(context["city"], make_fetch_json(settings.weather_proxy_url))
        keys = ("name", "country", "admin1", "latitude", "longitude")
        city = {key: places[0].get(key, "") for key in keys}

        async def limited(case):
            async with limit:
                row = await run_case(case, context, city, llm, mcp, settings)
                print("OK " if row["ok"] else "ERR", row["id"], row["expected"], "->",
                      row["actual"], row["confidence"], row["tools"], row["status"],
                      f"{row['duration_s']} с", flush=True)  # fmt: skip
                return row

        rows = await asyncio.gather(*(limited(case) for case in cases))
    finally:
        await mcp.close()
        await llm.close()
    correct = sum(row["ok"] for row in rows)
    summary = {"routing_accuracy": f"{correct}/{len(rows)}"}
    if not retry_errors:
        summary["passed"] = correct >= THRESHOLD
    print(summary)
    data["versions"] = [item for item in data["versions"] if item["version"] != version]
    data["versions"].append(
        {
            "version": version,
            "note": note,
            "only_previous_errors": retry_errors,
            "model": settings.llm_model,
            "router_temperature": 0.0,
            "specialist_temperature": 0.0,
            "min_confidence": MIN_CONFIDENCE,
            "context": context,
            "summary": summary,
            "cases": rows,
        }
    )
    body = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    await asyncio.to_thread(OUT.write_text, body, "utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.version, args.note, args.retry_errors))
