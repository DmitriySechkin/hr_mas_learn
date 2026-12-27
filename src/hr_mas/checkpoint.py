"""Checkpointer графа: снимки состояний в общей SQLite-БД сессий.

``AsyncSqliteSaver`` создаёт в БД таблицы ``checkpoints`` и ``writes`` и
сохраняет состояние графа после каждого шага. Соединение привязано к
event loop, поэтому его открывают контекстным менеджером ``open_checkpointer``
и передают в ``build_graph``.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from hr_mas.storage import SESSIONS_DB_PATH


@asynccontextmanager
async def open_checkpointer(
    db_path: Path | str | None = None,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Открыть checkpointer на БД сессий.

    Args:
        db_path: путь к SQLite-БД; по умолчанию ``data/sessions.db`` —
        та же БД, куда ``session_save`` пишет итоговые отчёты.

    Yields:
        Готовый к использованию ``AsyncSqliteSaver``.
    """
    path = Path(db_path) if db_path is not None else SESSIONS_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as checkpointer:
        # Создать таблицы checkpoints/writes сразу, не дожидаясь первого шага.
        await checkpointer.setup()
        yield checkpointer
