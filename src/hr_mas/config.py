"""Конфигурация приложения: переменные окружения, модели, тарифы, адрес MCP.

Секреты читаются только из переменных окружения (файл ``.env``), в коде их нет.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# ── LLM ──────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL: str = os.getenv(
    "OPENAI_BASE_URL", "https://litellm.standard-data.ru/v1"
)
# DEFUALT_MODEL_NAME — историческое имя переменной из ноутбука, оставлено для совместимости.
DEFAULT_MODEL: str = (
    os.getenv("DEFAULT_MODEL") or os.getenv("DEFUALT_MODEL_NAME") or "gpt-5.1"
)
# Таймауты HTTP-клиента LLM в секундах. Общий таймаут увеличен относительно
# стандартных 600 с OpenAI SDK: reasoning-модели могут долго формировать ответ.
LLM_TIMEOUT_SEC: float = float(os.getenv("LLM_TIMEOUT_SEC", "1800"))
LLM_CONNECT_TIMEOUT_SEC: float = float(
    os.getenv("LLM_CONNECT_TIMEOUT_SEC", "60")
)

# ── SuperJob / MCP-сервер ────────────────────────────────────────────
SUPERJOB_SECRET_KEY: str = os.getenv("SUPERJOB_SECRET_KEY", "")
MCP_SERVER_HOST: str = os.getenv("MCP_SERVER_HOST", "0.0.0.0")
MCP_SERVER_PORT: int = int(os.getenv("MCP_SERVER_PORT", "8801"))

# 0.0.0.0 — адрес для bind, а не для подключения клиента.
MCP_CLIENT_HOST: str = (
    "127.0.0.1" if MCP_SERVER_HOST in ("", "0.0.0.0") else MCP_SERVER_HOST
)
MCP_SERVER_URL: str = f"http://{MCP_CLIENT_HOST}:{MCP_SERVER_PORT}/mcp"

# ── Тарифы LLM (USD за 1M токенов) ───────────────────────────────────
PRICING: dict[str, dict[str, float]] = {
    "gpt-5.4-mini": {"input_price": 0.75, "output_price": 4.50},
    "gpt-5.4-nano": {"input_price": 0.20, "output_price": 1.25},
    "gpt-5.2": {"input_price": 1.75, "output_price": 14.00},
    "gpt-5.2-pro": {"input_price": 21.00, "output_price": 168.00},
    "gpt-5.1": {"input_price": 1.25, "output_price": 10.00},
    "gpt-4.1": {"input_price": 2.00, "output_price": 8.00},
    "gpt-4.1-mini": {"input_price": 0.40, "output_price": 1.60},
    "gpt-4o": {"input_price": 2.50, "output_price": 10.00},
    "gpt-4o-mini": {"input_price": 0.15, "output_price": 0.60},
}
