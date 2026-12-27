"""Запуск FastAPI-приложения HR-агента.

Запуск из корня проекта::

    uv run python -m scripts.run_api
    uv run python -m scripts.run_api --port 8000 --log-level info
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
for _path in (ROOT_DIR / "src", ROOT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import uvicorn  # noqa: E402

from hr_mas.api import app  # noqa: E402
from hr_mas.logging_config import configure_logging  # noqa: E402


def main() -> None:
    """Запустить uvicorn с FastAPI-приложением."""
    parser = argparse.ArgumentParser(description="FastAPI-сервер HR-агента.")
    parser.add_argument("--host", default="127.0.0.1", help="Адрес для bind.")
    parser.add_argument("--port", type=int, default=8000, help="Порт сервера.")
    parser.add_argument(
        "--log-level",
        default="info",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        help="Уровень логирования uvicorn.",
    )
    args = parser.parse_args()
    configure_logging()
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
