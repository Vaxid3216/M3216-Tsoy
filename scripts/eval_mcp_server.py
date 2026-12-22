"""MCP-сервер с зафиксированным временем: нужен только эксперименту лабы 3.

Запуск: python -m scripts.eval_mcp_server 2026-10-12T09:00:00+03:00
"""

import asyncio
import sys
from datetime import datetime

from app.mcp_server.__main__ import main

if __name__ == "__main__":
    now = datetime.fromisoformat(sys.argv[1])
    asyncio.run(main(clock=lambda: now))
